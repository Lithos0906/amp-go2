# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Script to play a checkpoint if an RL agent from RSL-RL."""

"""Launch Isaac Sim Simulator first."""

import argparse
from importlib.metadata import version

from isaaclab.app import AppLauncher

# local imports
import cli_args  # isort: skip

# add argparse arguments
parser = argparse.ArgumentParser(description="Train an RL agent with RSL-RL.")
parser.add_argument("--video", action="store_true", default=False, help="Record videos during training.")
parser.add_argument("--video_length", type=int, default=200, help="Length of the recorded video (in steps).")
parser.add_argument(
    "--disable_fabric", action="store_true", default=False, help="Disable fabric and use USD I/O operations."
)
parser.add_argument("--num_envs", type=int, default=None, help="Number of environments to simulate.")
parser.add_argument("--task", type=str, default=None, help="Name of the task.")
parser.add_argument(
    "--use_pretrained_checkpoint",
    action="store_true",
    help="Use the pre-trained checkpoint from Nucleus.",
)
parser.add_argument("--real-time", action="store_true", default=False, help="Run in real-time, if possible.")
# append RSL-RL cli arguments
cli_args.add_rsl_rl_args(parser)
# append AppLauncher cli args
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
# always enable cameras to record video
if args_cli.video:
    args_cli.enable_cameras = True

# launch omniverse app
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

"""Rest everything follows."""

import gymnasium as gym
import os
import time
import torch
import numpy as np
import matplotlib
matplotlib.use("Agg")  # headless backend, no display needed
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

from rsl_rl.runners import OnPolicyRunner

import isaaclab_tasks  # noqa: F401
from isaaclab.envs import DirectMARLEnv, multi_agent_to_single_agent
from isaaclab.utils.assets import retrieve_file_path
from isaaclab.utils.dict import print_dict
from isaaclab_rl.rsl_rl import RslRlOnPolicyRunnerCfg, RslRlVecEnvWrapper, export_policy_as_jit, export_policy_as_onnx
from isaaclab_tasks.utils import get_checkpoint_path

import unitree_rl_lab.tasks  # noqa: F401
from unitree_rl_lab.utils.parser_cfg import parse_env_cfg


# ---------------------------------------------------------------------------
# Foot contact diagram
# ---------------------------------------------------------------------------
# Foot order in contact sensor (alphabetical): FL=0, FR=1, RL=2, RR=3
FOOT_NAMES  = ["FL", "FR", "RL", "RR"]
FOOT_COLORS = ["#90CAF9", "#FFCC80", "#A5D6A7", "#F48FB1"]  # muted blue, orange, green, pink

RECORD_STEPS = 100   # 2 s at step_dt=0.02 s
CONTACT_THRESHOLD = 5.0  # N, same as reward functions


def _get_foot_contact(env_unwrapped) -> np.ndarray:
    """
    Return binary contact array of shape (4,) for env index 0.
    True = foot in contact.
    Uses net_forces_w z-component from the contact sensor.
    """
    sensor = env_unwrapped.scene.sensors["contact_forces"]
    # body_ids for ".*_foot" — alphabetical: FL=0,FR=1,RL=2,RR=3
    forces_z = sensor.data.net_forces_w[0, :, 2]  # env 0, all bodies, z
    # sensor body_ids may be a subset; find foot indices
    foot_ids = sensor.find_bodies(".*_foot")[0]  # returns list of indices
    contact = forces_z[foot_ids].abs().cpu().numpy() > CONTACT_THRESHOLD
    return contact  # shape (4,)


def plot_foot_contact_diagram(
    contact_log: np.ndarray,   # shape (T, 4), bool
    dt: float,
    save_path: str,
    title: str = "Foot Contact Diagram",
) -> None:
    """
    Draw a Gantt-style foot contact diagram.
    Each row is one foot; filled bars = in contact, empty = airborne.
    """
    T, n_feet = contact_log.shape
    time_axis = np.arange(T) * dt  # seconds

    fig, axes = plt.subplots(n_feet, 1, figsize=(12, 4), sharex=True)
    fig.suptitle(title, fontsize=13, fontweight="bold")

    for i, (ax, name, color) in enumerate(zip(axes, FOOT_NAMES, FOOT_COLORS)):
        # Fill contact spans
        in_contact = contact_log[:, i].astype(float)
        ax.fill_between(time_axis, 0, in_contact, step="post",
                        color=color, alpha=0.85, linewidth=0)
        ax.set_ylim(-0.1, 1.3)
        ax.set_yticks([])
        ax.set_ylabel(name, rotation=0, labelpad=28, fontsize=10,
                      color=color, fontweight="bold")
        ax.axhline(0.5, color="grey", linewidth=0.4, linestyle="--", alpha=0.5)
        ax.spines[["top", "right"]].set_visible(False)

    axes[-1].set_xlabel("Time (s)", fontsize=10)
    axes[-1].set_xlim(0, time_axis[-1])

    # x-grid
    for ax in axes:
        ax.grid(axis="x", color="grey", linewidth=0.3, alpha=0.4)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"[INFO] Foot contact diagram saved to: {save_path}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    """Play with RSL-RL agent."""
    # parse configuration
    env_cfg = parse_env_cfg(
        args_cli.task,
        device=args_cli.device,
        num_envs=args_cli.num_envs,
        use_fabric=not args_cli.disable_fabric,
        entry_point_key="play_env_cfg_entry_point",
    )
    agent_cfg: RslRlOnPolicyRunnerCfg = cli_args.parse_rsl_rl_cfg(args_cli.task, args_cli)

    # specify directory for logging experiments
    log_root_path = os.path.join("logs", "rsl_rl", agent_cfg.experiment_name)
    log_root_path = os.path.abspath(log_root_path)
    print(f"[INFO] Loading experiment from directory: {log_root_path}")
    if args_cli.use_pretrained_checkpoint:
        resume_path = get_published_pretrained_checkpoint("rsl_rl", args_cli.task)
        if not resume_path:
            print("[INFO] Unfortunately a pre-trained checkpoint is currently unavailable for this task.")
            return
    elif args_cli.checkpoint:
        resume_path = retrieve_file_path(args_cli.checkpoint)
    else:
        resume_path = get_checkpoint_path(log_root_path, agent_cfg.load_run, agent_cfg.load_checkpoint)

    log_dir = os.path.dirname(resume_path)

    # create isaac environment
    env = gym.make(args_cli.task, cfg=env_cfg, render_mode="rgb_array" if args_cli.video else None)

    # convert to single-agent instance if required by the RL algorithm
    if isinstance(env.unwrapped, DirectMARLEnv):
        env = multi_agent_to_single_agent(env)

    # wrap for video recording
    if args_cli.video:
        video_kwargs = {
            "video_folder": os.path.join(log_dir, "videos", "play"),
            "step_trigger": lambda step: step == 0,
            "video_length": args_cli.video_length,
            "disable_logger": True,
        }
        print("[INFO] Recording videos during training.")
        print_dict(video_kwargs, nesting=4)
        env = gym.wrappers.RecordVideo(env, **video_kwargs)

    # wrap around environment for rsl-rl
    env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)

    print(f"[INFO]: Loading model checkpoint from: {resume_path}")
    # load previously trained model
    if not hasattr(agent_cfg, "class_name") or agent_cfg.class_name == "OnPolicyRunner":
        runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
    elif agent_cfg.class_name == "DistillationRunner":
        from rsl_rl.runners import DistillationRunner
        runner = DistillationRunner(env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
    else:
        raise ValueError(f"Unsupported runner class: {agent_cfg.class_name}")
    runner.load(resume_path)

    # obtain the trained policy for inference
    policy = runner.get_inference_policy(device=env.unwrapped.device)

    # extract the neural network module
    try:
        policy_nn = runner.alg.policy
    except AttributeError:
        policy_nn = runner.alg.actor_critic

    # extract the normalizer
    if hasattr(policy_nn, "actor_obs_normalizer"):
        normalizer = policy_nn.actor_obs_normalizer
    elif hasattr(policy_nn, "student_obs_normalizer"):
        normalizer = policy_nn.student_obs_normalizer
    else:
        normalizer = None

    # export policy to onnx/jit
    export_model_dir = os.path.join(os.path.dirname(resume_path), "exported")
    export_policy_as_jit(policy_nn, normalizer=normalizer, path=export_model_dir, filename="policy.pt")
    export_policy_as_onnx(policy_nn, normalizer=normalizer, path=export_model_dir, filename="policy.onnx")

    dt = env.unwrapped.step_dt

    # reset environment
    obs, _ = env.get_observations() if version("rsl-rl-lib").startswith("2.3.") else (env.get_observations(), None)

    # ------------------------------------------------------------------
    # Set max forward velocity command for env 0 immediately after reset
    # so the robot starts moving forward at full speed from step 0.
    # ------------------------------------------------------------------
    env_unwrapped = env.unwrapped
    try:
        cmd_manager = env_unwrapped.command_manager
        # Get the limit range max lin_vel_x from the command config
        max_vx = env_cfg.commands.base_velocity.limit_ranges.lin_vel_x[1]
        # Override command for env 0: [vx, vy, wz]
        cmd_manager.get_command("base_velocity")[0, 0] = max_vx
        cmd_manager.get_command("base_velocity")[0, 1] = 0.0
        cmd_manager.get_command("base_velocity")[0, 2] = 0.0
        print(f"[INFO] Command set to max forward velocity: vx={max_vx:.2f} m/s")
    except Exception as e:
        print(f"[WARN] Could not set command directly: {e}")

    # ------------------------------------------------------------------
    # Contact log buffer for foot contact diagram
    # ------------------------------------------------------------------
    contact_log = np.zeros((RECORD_STEPS, 4), dtype=bool)
    recording = True
    diagram_saved = False

    timestep = 0
    # simulate environment
    while simulation_app.is_running():
        start_time = time.time()
        with torch.inference_mode():
            actions = policy(obs)
            obs, _, _, _ = env.step(actions)

            # ---- record foot contact for diagram ----
            if recording and timestep < RECORD_STEPS:
                try:
                    contact_log[timestep] = _get_foot_contact(env_unwrapped)
                except Exception as e:
                    if timestep == 0:
                        print(f"[WARN] Could not read foot contact: {e}")

            # ---- save diagram once recording is done, then exit ----
            if recording and timestep == RECORD_STEPS - 1 and not diagram_saved:
                recording = False
                diagram_saved = True
                save_path = os.path.join(log_dir, "foot_contact_diagram.png")
                task_name = args_cli.task if args_cli.task else "policy"
                plot_foot_contact_diagram(
                    contact_log,
                    dt=dt,
                    save_path=save_path,
                    title=f"Foot Contact Diagram — {task_name} (2 s, max fwd vel)",
                )
                break  # 2 秒采集完毕，直接退出

            timestep += 1

        if args_cli.video and timestep == args_cli.video_length:
            break

        # time delay for real-time evaluation
        sleep_time = dt - (time.time() - start_time)
        if args_cli.real_time and sleep_time > 0:
            time.sleep(sleep_time)

    # close the simulator
    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()
