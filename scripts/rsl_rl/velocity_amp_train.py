# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Train the Go2 lateral policy with an AMP discriminator imitation reward.

The expert motion clips are produced by `record_lateral_amp.py`. The runner
(`AMPOnPolicyRunner`) injects an AMP reward into every env step and trains a
discriminator alongside PPO.
"""

import gymnasium as gym
import pathlib
import sys

sys.path.insert(0, f"{pathlib.Path(__file__).parent.parent}")
from list_envs import import_packages  # noqa: F401
sys.path.pop(0)

tasks = []
for task_spec in gym.registry.values():
    if "Unitree" in task_spec.id and "Isaac" not in task_spec.id:
        tasks.append(task_spec.id)

import argparse
import argcomplete

from isaaclab.app import AppLauncher
import cli_args  # isort: skip


parser = argparse.ArgumentParser(description="Train the Go2 velocity policy with AMP.")
parser.add_argument("--video", action="store_true", default=False)
parser.add_argument("--video_length", type=int, default=200)
parser.add_argument("--video_interval", type=int, default=2000)
parser.add_argument("--num_envs", type=int, default=None)
parser.add_argument("--task", type=str, default="Unitree-Go2-Velocity-Amp", choices=tasks)
parser.add_argument("--seed", type=int, default=None)
parser.add_argument("--max_iterations", type=int, default=None)
parser.add_argument("--distributed", action="store_true", default=False)

# AMP-specific knobs
parser.add_argument(
    "--amp_motion_files",
    type=str,
    default="logs/amp_data/go2_motion/*.txt",
    help="Glob for expert AMP JSON clips.",
)
parser.add_argument("--amp_reward_coef", type=float, default=0.05)
parser.add_argument(
    "--amp_flight_coef_scale",
    type=float,
    default=0.0,
    help="Multiplier on AMP reward inside intended flight windows.",
)
parser.add_argument(
    "--amp_flight_window",
    type=float,
    default=0.14,
    help="Half-width of KF3/KF7 windows where AMP reward is reduced.",
)
parser.add_argument("--amp_lr", type=float, default=5e-5)
parser.add_argument("--amp_batch_size", type=int, default=4096)
parser.add_argument("--amp_num_substeps", type=int, default=2)
parser.add_argument("--amp_replay_capacity", type=int, default=200_000)
parser.add_argument("--amp_grad_pen", type=float, default=10.0)
parser.add_argument(
    "--amp_hidden_dims", type=int, nargs="+", default=[512, 256],
    help="Hidden layer sizes for the AMP discriminator MLP.",
)
parser.add_argument(
    "--amp_synthesize_flight", type=int, default=1,
    help="Kept for compatibility. AMP obs now excludes foot contact, so this has no effect.",
)
parser.add_argument(
    "--amp_flight_period", type=float, default=1.0,
    help="Gait period (seconds) used to compute phase for flight synthesis.",
)

cli_args.add_rsl_rl_args(parser)
AppLauncher.add_app_launcher_args(parser)
argcomplete.autocomplete(parser)
args_cli, hydra_args = parser.parse_known_args()

if args_cli.video:
    args_cli.enable_cameras = True

sys.argv = [sys.argv[0]] + hydra_args

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app


import importlib.metadata as metadata
import inspect
import os
import shutil
import torch
from datetime import datetime
from packaging import version

import gymnasium as gym  # noqa: E402

import isaaclab_tasks  # noqa: F401
from isaaclab.envs import (
    DirectMARLEnv,
    DirectMARLEnvCfg,
    DirectRLEnvCfg,
    ManagerBasedRLEnvCfg,
    multi_agent_to_single_agent,
)
from isaaclab.utils.dict import print_dict
from isaaclab.utils.io import dump_yaml
from isaaclab_rl.rsl_rl import RslRlOnPolicyRunnerCfg, RslRlVecEnvWrapper
from isaaclab_tasks.utils import get_checkpoint_path
from isaaclab_tasks.utils.hydra import hydra_task_config

import unitree_rl_lab.tasks  # noqa: F401
from unitree_rl_lab.algorithms.amp import AMPOnPolicyRunner
from unitree_rl_lab.utils.export_deploy_cfg import export_deploy_cfg

# Verify rsl-rl version is recent enough for distributed (matches stock train.py).
RSL_RL_VERSION = "2.3.1"
installed_version = metadata.version("rsl-rl-lib")
if args_cli.distributed and version.parse(installed_version) < version.parse(RSL_RL_VERSION):
    print(f"Need rsl-rl-lib >= {RSL_RL_VERSION}, have {installed_version}")
    exit(1)

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
torch.backends.cudnn.deterministic = False
torch.backends.cudnn.benchmark = False


def _resolve_amp_glob(pattern: str) -> str:
    if os.path.isabs(pattern):
        return pattern
    # resolve relative to CWD so the user can run from project root.
    return os.path.abspath(pattern)


@hydra_task_config(args_cli.task, "rsl_rl_cfg_entry_point")
def main(env_cfg: ManagerBasedRLEnvCfg | DirectRLEnvCfg | DirectMARLEnvCfg, agent_cfg: RslRlOnPolicyRunnerCfg):
    import inspect
    print("[DEBUG] cfg file:", inspect.getfile(env_cfg.__class__))
    agent_cfg = cli_args.update_rsl_rl_cfg(agent_cfg, args_cli)
    env_cfg.scene.num_envs = args_cli.num_envs if args_cli.num_envs is not None else env_cfg.scene.num_envs
    agent_cfg.max_iterations = (
        args_cli.max_iterations if args_cli.max_iterations is not None else agent_cfg.max_iterations
    )
    env_cfg.seed = agent_cfg.seed
    env_cfg.sim.device = args_cli.device if args_cli.device is not None else env_cfg.sim.device

    if args_cli.distributed:
        env_cfg.sim.device = f"cuda:{app_launcher.local_rank}"
        agent_cfg.device = f"cuda:{app_launcher.local_rank}"
        seed = agent_cfg.seed + app_launcher.local_rank
        env_cfg.seed = seed
        agent_cfg.seed = seed

    log_root_path = os.path.abspath(os.path.join("logs", "rsl_rl", agent_cfg.experiment_name))
    print(f"[INFO] Logging experiment in: {log_root_path}")
    log_dir = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    if agent_cfg.run_name:
        log_dir += f"_{agent_cfg.run_name}"
    log_dir = os.path.join(log_root_path, log_dir)

    env = gym.make(args_cli.task, cfg=env_cfg, render_mode="rgb_array" if args_cli.video else None)
    if isinstance(env.unwrapped, DirectMARLEnv):
        env = multi_agent_to_single_agent(env)

    resume_path = None
    if agent_cfg.resume:
        # Honor an explicit .pt path passed via --checkpoint (matches play.py).
        ckpt_arg = agent_cfg.load_checkpoint
        if isinstance(ckpt_arg, str) and ckpt_arg.endswith(".pt") and os.path.isfile(ckpt_arg):
            resume_path = os.path.abspath(ckpt_arg)
            print(f"[INFO] Resuming from explicit file: {resume_path}")
        else:
            try:
                resume_path = get_checkpoint_path(log_root_path, agent_cfg.load_run, ckpt_arg)
            except (FileNotFoundError, ValueError) as e:
                print(f"[INFO] No prior checkpoint found ({e}); training from scratch.")
                resume_path = None

    if args_cli.video:
        video_kwargs = {
            "video_folder": os.path.join(log_dir, "videos", "train"),
            "step_trigger": lambda step: step % args_cli.video_interval == 0,
            "video_length": args_cli.video_length,
            "disable_logger": True,
        }
        print_dict(video_kwargs, nesting=4)
        env = gym.wrappers.RecordVideo(env, **video_kwargs)

    env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)

    amp_cfg = {
        "motion_files": _resolve_amp_glob(args_cli.amp_motion_files),
        "amp_reward_coef": args_cli.amp_reward_coef,
        "flight_coef_scale": args_cli.amp_flight_coef_scale,
        "flight_window": args_cli.amp_flight_window,
        "learning_rate": args_cli.amp_lr,
        "batch_size": args_cli.amp_batch_size,
        "num_substeps": args_cli.amp_num_substeps,
        "replay_capacity": args_cli.amp_replay_capacity,
        "grad_penalty": args_cli.amp_grad_pen,
        "hidden_dims": tuple(args_cli.amp_hidden_dims),
        "synthesize_flight": bool(args_cli.amp_synthesize_flight),
        "flight_period": args_cli.amp_flight_period,
    }

    runner = AMPOnPolicyRunner(
        env, agent_cfg.to_dict(), log_dir=log_dir, device=agent_cfg.device, amp_cfg=amp_cfg,
    )
    runner.add_git_repo_to_log(__file__)

    if resume_path is not None:
        print(f"[INFO] Loading checkpoint from: {resume_path}")
        runner.load(resume_path)

    dump_yaml(os.path.join(log_dir, "params", "env.yaml"), env_cfg)
    dump_yaml(os.path.join(log_dir, "params", "agent.yaml"), agent_cfg)
    dump_yaml(os.path.join(log_dir, "params", "amp.yaml"), amp_cfg)
    export_deploy_cfg(env.unwrapped, log_dir)
    shutil.copy(
        inspect.getfile(env_cfg.__class__),
        os.path.join(log_dir, "params", os.path.basename(inspect.getfile(env_cfg.__class__))),
    )

    runner.learn(num_learning_iterations=agent_cfg.max_iterations, init_at_random_ep_len=True)
    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()
