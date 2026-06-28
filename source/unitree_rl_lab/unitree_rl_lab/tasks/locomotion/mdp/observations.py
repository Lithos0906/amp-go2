from __future__ import annotations

import torch
from typing import TYPE_CHECKING
from isaaclab.sensors import ContactSensor
from isaaclab.managers import SceneEntityCfg

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


def gait_phase(env: ManagerBasedRLEnv, period: float) -> torch.Tensor:
    if not hasattr(env, "episode_length_buf"):
        env.episode_length_buf = torch.zeros(env.num_envs, device=env.device, dtype=torch.long)

    global_phase = (env.episode_length_buf * env.step_dt) % period / period

    phase = torch.zeros(env.num_envs, 2, device=env.device)
    phase[:, 0] = torch.sin(global_phase * torch.pi * 2.0)
    phase[:, 1] = torch.cos(global_phase * torch.pi * 2.0)
    return phase


def contact_state(env: ManagerBasedRLEnv, sensor_cfg: SceneEntityCfg, threshold: float = 1.0) -> torch.Tensor:
    """Returns binary contact state for each foot. Shape: (num_envs, num_feet)"""
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    net_contact_forces = contact_sensor.data.net_forces_w[:, sensor_cfg.body_ids, :]  # (num_envs, num_feet, 3)
    is_contact = torch.norm(net_contact_forces, dim=-1) > threshold  # (num_envs, num_feet)
    return is_contact.float()


def env_friction(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),) -> torch.Tensor:
    """Returns the friction coefficient for each environment (privileged information)."""
    asset = env.scene[asset_cfg.name]
    if hasattr(env, "friction_coeffs"):
        return env.friction_coeffs.unsqueeze(-1)
    return torch.ones(env.num_envs, 1, device=env.device)


def body_mass_normalized(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"), ) -> torch.Tensor:
    """Total mass of the base / 10 (privileged information)."""
    asset = env.scene[asset_cfg.name]
    mass = asset.data.default_mass[:, 0:1]
    return mass / 10.0
