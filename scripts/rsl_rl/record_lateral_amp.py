# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Record rollout data from a trained Go2 lateral policy for AMP/motion analysis."""

import argparse
from datetime import datetime
from importlib.metadata import version
import json
import os

from isaaclab.app import AppLauncher

import cli_args  # isort: skip


parser = argparse.ArgumentParser(description="Record Go2 lateral policy rollouts as AMP-style data.")
parser.add_argument("--task", type=str, default="Unitree-Go2-Lateral", help="Name of the task.")
parser.add_argument("--num_envs", type=int, default=256, help="Number of parallel environments to record.")
parser.add_argument("--steps", type=int, default=1000, help="Number of policy steps to record after warmup.")
parser.add_argument("--warmup_steps", type=int, default=100, help="Number of unrecorded warmup steps.")
parser.add_argument("--record_every", type=int, default=1, help="Record every N policy steps.")
parser.add_argument("--cmd_x", type=float, default=0.3, help="Commanded forward velocity.")
parser.add_argument("--cmd_y", type=float, default=0.0, help="Commanded lateral velocity.")
parser.add_argument("--cmd_yaw", type=float, default=0.0, help="Commanded yaw velocity.")
parser.add_argument(
    "--output",
    type=str,
    default=None,
    help="Output .pt path. Defaults to logs/amp_data/go2_lateral_amp_<timestamp>.pt.",
)
parser.add_argument(
    "--amp_json_dir",
    type=str,
    default=None,
    help="Optional directory to also dump per-env AMPLoader-compatible JSON clips. "
         "Defaults to <output_dir>/amp_json next to the .pt file.",
)
parser.add_argument(
    "--amp_envs_to_dump",
    type=int,
    default=8,
    help="Number of envs to export as separate AMP JSON motion clips.",
)
parser.add_argument(
    "--amp_motion_weight",
    type=float,
    default=1.0,
    help="MotionWeight field to write into each AMP JSON clip.",
)
parser.add_argument("--disable_fabric", action="store_true", default=False, help="Disable fabric and use USD I/O.")

cli_args.add_rsl_rl_args(parser)
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app


import gymnasium as gym
import torch

from rsl_rl.runners import OnPolicyRunner

import isaaclab_tasks  # noqa: F401
from isaaclab.envs import DirectMARLEnv, multi_agent_to_single_agent
from isaaclab.utils.assets import retrieve_file_path
from isaaclab_rl.rsl_rl import RslRlOnPolicyRunnerCfg, RslRlVecEnvWrapper
from isaaclab_tasks.utils import get_checkpoint_path

import unitree_rl_lab.tasks  # noqa: F401
from unitree_rl_lab.utils.parser_cfg import parse_env_cfg


FOOT_BODY_NAMES = ["FL_foot", "FR_foot", "RL_foot", "RR_foot"]

# AMPLoader expects leg-major joint ordering: [FL, FR, RL, RR] x [hip, thigh, calf].
AMP_JOINT_ORDER = [
    "FL_hip_joint", "FL_thigh_joint", "FL_calf_joint",
    "FR_hip_joint", "FR_thigh_joint", "FR_calf_joint",
    "RL_hip_joint", "RL_thigh_joint", "RL_calf_joint",
    "RR_hip_joint", "RR_thigh_joint", "RR_calf_joint",
]
AMP_MIN_CLIP_FRAMES = 30


def _quat_apply_inverse(q: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """Rotate v by inverse of quaternion q (w, x, y, z). Both shapes broadcast over leading dims."""
    qw, qx, qy, qz = q[..., 0:1], q[..., 1:2], q[..., 2:3], q[..., 3:4]
    # conjugate (w, -x, -y, -z)
    t = 2.0 * torch.cross(torch.cat([-qx, -qy, -qz], dim=-1), v, dim=-1)
    return v + qw * t + torch.cross(torch.cat([-qx, -qy, -qz], dim=-1), t, dim=-1)


def _set_command(env, cmd_x: float, cmd_y: float, cmd_yaw: float) -> None:
    """Overwrite the velocity command buffer for deterministic recording."""
    try:
        cmd_term = env.unwrapped.command_manager.get_term("base_velocity")
        cmd_term.vel_command_b[:, 0] = cmd_x
        cmd_term.vel_command_b[:, 1] = cmd_y
        cmd_term.vel_command_b[:, 2] = cmd_yaw
    except Exception:
        pass


def _get_obs(env):
    obs = env.get_observations()
    if version("rsl-rl-lib").startswith("2.3.") and isinstance(obs, tuple):
        obs, _ = obs
    return obs


def _stack_list(items: list[torch.Tensor]) -> torch.Tensor:
    return torch.stack(items, dim=0).contiguous()


def _build_joint_perm(joint_names: list[str]) -> list[int]:
    perm = []
    for name in AMP_JOINT_ORDER:
        if name not in joint_names:
            raise RuntimeError(f"Robot joint '{name}' not found in {joint_names}")
        perm.append(joint_names.index(name))
    return perm


def _segments_from_dones(dones_env: torch.Tensor, min_len: int) -> list[tuple[int, int]]:
    """Return [start, end) segments of consecutive frames where no done occurs inside."""
    T = dones_env.shape[0]
    # frame t is "after step t"; dones[t] True ⇒ env was reset between frame t and frame t+1.
    # so a clean segment is [start, t+1) for the largest t with no done in [start, t].
    segments = []
    start = 0
    for t in range(T):
        if bool(dones_env[t]):
            if (t + 1) - start >= min_len:
                segments.append((start, t + 1))
            start = t + 1
    if T - start >= min_len:
        segments.append((start, T))
    return segments


def _export_amp_json(data: dict, joint_names: list[str], step_dt: float,
                     env_origins: torch.Tensor, motion_weight: float,
                     out_dir: str, max_envs: int) -> int:
    """Dump up to `max_envs` envs as AMPLoader-compatible JSON motion clips.

    Frame layout (65 dim): root_pos(3) + root_rot_xyzw(4) + joint_pos(12) +
    toe_pos_local(12, FL/FR/RL/RR) + lin_vel_w(3) + ang_vel_w(3) + joint_vel(12) +
    toe_vel_local(12) + foot_contact(4, FL/FR/RL/RR as 0/1 floats).

    The trailing 4 contact floats let AMP synthesize flight by zeroing them in
    selected phase windows during loading (amp_loader.synthesize_flight).
    """
    perm = _build_joint_perm(joint_names)
    perm_t = torch.tensor(perm, dtype=torch.long)

    root_pos = data["root_pos_w"]  # (T, N, 3)
    root_quat_wxyz = data["root_quat_w"]  # (T, N, 4)
    joint_pos = data["joint_pos"][:, :, perm_t]  # (T, N, 12)
    joint_vel = data["joint_vel"][:, :, perm_t]  # (T, N, 12)
    foot_pos_w = data["foot_pos_w"]  # (T, N, 4, 3)
    foot_vel_w = data["foot_lin_vel_w"]  # (T, N, 4, 3)
    lin_vel_w = data["root_lin_vel_w"]  # (T, N, 3)
    ang_vel_w = data["root_ang_vel_w"]  # (T, N, 3)
    foot_contact = data["foot_contact"].float()  # (T, N, 4) bool->float
    dones = data["dones"]  # (T, N) bool

    T, N = root_pos.shape[0], root_pos.shape[1]
    env_origins = env_origins.to(root_pos.dtype)  # (N, 3)

    # Convert root pos to local (subtract env origin).
    root_pos_local = root_pos - env_origins.unsqueeze(0)

    # Convert foot pos/vel to base frame: rotate (foot_pos_w - root_pos_w) by quat_inv.
    # broadcast quat (T,N,4) to (T,N,1,4) over the 4 feet
    quat_b = root_quat_wxyz.unsqueeze(2).expand(-1, -1, 4, -1)
    foot_pos_local = _quat_apply_inverse(quat_b, foot_pos_w - root_pos.unsqueeze(2))
    foot_vel_local = _quat_apply_inverse(quat_b, foot_vel_w)

    # Reorder quat (w, x, y, z) -> (x, y, z, w) for pybullet/AMP convention.
    root_quat_xyzw = torch.cat([root_quat_wxyz[..., 1:], root_quat_wxyz[..., 0:1]], dim=-1)

    os.makedirs(out_dir, exist_ok=True)
    written = 0
    target_envs = min(max_envs, N)

    for env_idx in range(N):
        if written >= target_envs:
            break
        segments = _segments_from_dones(dones[:, env_idx], min_len=AMP_MIN_CLIP_FRAMES)
        if not segments:
            continue
        # Pick the longest segment per env.
        s, e = max(segments, key=lambda se: se[1] - se[0])
        frames_t = torch.cat(
            [
                root_pos_local[s:e, env_idx],                        # 3
                root_quat_xyzw[s:e, env_idx],                        # 4
                joint_pos[s:e, env_idx],                             # 12
                foot_pos_local[s:e, env_idx].reshape(e - s, 12),     # 12
                lin_vel_w[s:e, env_idx],                             # 3
                ang_vel_w[s:e, env_idx],                             # 3
                joint_vel[s:e, env_idx],                             # 12
                foot_vel_local[s:e, env_idx].reshape(e - s, 12),     # 12
                foot_contact[s:e, env_idx],                          # 4
            ],
            dim=-1,
        )
        clip = {
            "LoopMode": "Wrap",
            "FrameDuration": float(step_dt),
            "EnableCycleOffsetPosition": True,
            "EnableCycleOffsetRotation": False,
            "MotionWeight": float(motion_weight),
            "Frames": frames_t.tolist(),
        }
        json_path = os.path.join(out_dir, f"go2_lateral_env{env_idx:03d}.txt")
        with open(json_path, "w") as f:
            json.dump(clip, f)
        written += 1

    return written


def main():
    env_cfg = parse_env_cfg(
        args_cli.task,
        device=args_cli.device,
        num_envs=args_cli.num_envs,
        use_fabric=not args_cli.disable_fabric,
        entry_point_key="play_env_cfg_entry_point",
    )
    agent_cfg: RslRlOnPolicyRunnerCfg = cli_args.parse_rsl_rl_cfg(args_cli.task, args_cli)

    log_root_path = os.path.abspath(os.path.join("logs", "rsl_rl", agent_cfg.experiment_name))
    if args_cli.checkpoint:
        resume_path = retrieve_file_path(args_cli.checkpoint)
    else:
        resume_path = get_checkpoint_path(log_root_path, agent_cfg.load_run, agent_cfg.load_checkpoint)

    env = gym.make(args_cli.task, cfg=env_cfg, render_mode=None)
    if isinstance(env.unwrapped, DirectMARLEnv):
        env = multi_agent_to_single_agent(env)

    env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
    base_env = env.unwrapped
    device = base_env.device

    print(f"[INFO] Loading policy checkpoint: {resume_path}")
    runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
    runner.load(resume_path)
    policy = runner.get_inference_policy(device=device)

    robot = base_env.scene["robot"]
    contact_sensor = base_env.scene.sensors["contact_forces"]
    foot_body_ids, foot_body_names = robot.find_bodies(FOOT_BODY_NAMES, preserve_order=True)
    foot_sensor_ids, foot_sensor_names = contact_sensor.find_bodies(FOOT_BODY_NAMES, preserve_order=True)

    if foot_body_names != FOOT_BODY_NAMES:
        raise RuntimeError(f"Unexpected robot foot body order: {foot_body_names}")
    if foot_sensor_names != FOOT_BODY_NAMES:
        raise RuntimeError(f"Unexpected contact foot body order: {foot_sensor_names}")

    obs = _get_obs(env)
    _set_command(env, args_cli.cmd_x, args_cli.cmd_y, args_cli.cmd_yaw)

    print(
        f"[INFO] Recording: num_envs={args_cli.num_envs}, warmup={args_cli.warmup_steps}, "
        f"steps={args_cli.steps}, cmd=({args_cli.cmd_x}, {args_cli.cmd_y}, {args_cli.cmd_yaw})"
    )

    with torch.inference_mode():
        for _ in range(args_cli.warmup_steps):
            _set_command(env, args_cli.cmd_x, args_cli.cmd_y, args_cli.cmd_yaw)
            actions = policy(obs)
            obs, _, _, _ = env.step(actions)

    buffers: dict[str, list[torch.Tensor]] = {
        "obs": [],
        "actions": [],
        "commands": [],
        "phase": [],
        "root_pos_w": [],
        "root_quat_w": [],
        "root_lin_vel_w": [],
        "root_ang_vel_w": [],
        "root_lin_vel_b": [],
        "root_ang_vel_b": [],
        "projected_gravity_b": [],
        "joint_pos": [],
        "joint_vel": [],
        "foot_pos_w": [],
        "foot_lin_vel_w": [],
        "foot_contact_force_w": [],
        "foot_contact": [],
        "foot_current_air_time": [],
        "foot_current_contact_time": [],
        "dones": [],
    }

    with torch.inference_mode():
        for step in range(args_cli.steps):
            _set_command(env, args_cli.cmd_x, args_cli.cmd_y, args_cli.cmd_yaw)
            actions = policy(obs)

            should_record = (step % args_cli.record_every) == 0
            if should_record:
                phase = (base_env.episode_length_buf * base_env.step_dt) % 1.0
                cmd = base_env.command_manager.get_command("base_velocity")
                foot_force = contact_sensor.data.net_forces_w[:, foot_sensor_ids, :]
                foot_contact = foot_force[..., 2] > 1.0

                buffers["obs"].append(obs.detach().cpu())
                buffers["actions"].append(actions.detach().cpu())
                buffers["commands"].append(cmd.detach().cpu())
                buffers["phase"].append(phase.detach().cpu())
                buffers["root_pos_w"].append(robot.data.root_pos_w.detach().cpu())
                buffers["root_quat_w"].append(robot.data.root_quat_w.detach().cpu())
                buffers["root_lin_vel_w"].append(robot.data.root_lin_vel_w.detach().cpu())
                buffers["root_ang_vel_w"].append(robot.data.root_ang_vel_w.detach().cpu())
                buffers["root_lin_vel_b"].append(robot.data.root_lin_vel_b.detach().cpu())
                buffers["root_ang_vel_b"].append(robot.data.root_ang_vel_b.detach().cpu())
                buffers["projected_gravity_b"].append(robot.data.projected_gravity_b.detach().cpu())
                buffers["joint_pos"].append(robot.data.joint_pos.detach().cpu())
                buffers["joint_vel"].append(robot.data.joint_vel.detach().cpu())
                buffers["foot_pos_w"].append(robot.data.body_pos_w[:, foot_body_ids, :].detach().cpu())
                buffers["foot_lin_vel_w"].append(robot.data.body_lin_vel_w[:, foot_body_ids, :].detach().cpu())
                buffers["foot_contact_force_w"].append(foot_force.detach().cpu())
                buffers["foot_contact"].append(foot_contact.detach().cpu())
                buffers["foot_current_air_time"].append(
                    contact_sensor.data.current_air_time[:, foot_sensor_ids].detach().cpu()
                )
                buffers["foot_current_contact_time"].append(
                    contact_sensor.data.current_contact_time[:, foot_sensor_ids].detach().cpu()
                )

            obs, _, dones, _ = env.step(actions)
            if should_record:
                buffers["dones"].append(dones.detach().cpu())

            if (step + 1) % 200 == 0:
                print(f"[INFO] recorded step {step + 1}/{args_cli.steps}")

    output_path = args_cli.output
    if output_path is None:
        timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        output_path = os.path.join("logs", "amp_data", f"go2_lateral_amp_{timestamp}.pt")
    output_path = os.path.abspath(output_path)
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    data = {name: _stack_list(values) for name, values in buffers.items()}
    data["meta"] = {
        "task": args_cli.task,
        "checkpoint": resume_path,
        "num_envs": args_cli.num_envs,
        "steps": args_cli.steps,
        "warmup_steps": args_cli.warmup_steps,
        "record_every": args_cli.record_every,
        "step_dt": base_env.step_dt,
        "command": [args_cli.cmd_x, args_cli.cmd_y, args_cli.cmd_yaw],
        "joint_names": list(robot.data.joint_names),
        "body_names": list(robot.body_names),
        "foot_body_names": foot_body_names,
        "foot_sensor_names": foot_sensor_names,
    }

    torch.save(data, output_path)
    print(f"[INFO] Saved AMP rollout data: {output_path}")
    print(f"[INFO] Samples: frames={data['joint_pos'].shape[0]}, envs={data['joint_pos'].shape[1]}")

    # Dump AMPLoader-compatible JSON clips (per env, longest no-reset segment).
    amp_json_dir = args_cli.amp_json_dir or os.path.join(os.path.dirname(output_path), "amp_json")
    env_origins = base_env.scene.env_origins.detach().cpu()
    written = _export_amp_json(
        data=data,
        joint_names=list(robot.data.joint_names),
        step_dt=base_env.step_dt,
        env_origins=env_origins,
        motion_weight=args_cli.amp_motion_weight,
        out_dir=amp_json_dir,
        max_envs=args_cli.amp_envs_to_dump,
    )
    print(f"[INFO] Wrote {written} AMP JSON motion clips to {amp_json_dir}")

    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()
