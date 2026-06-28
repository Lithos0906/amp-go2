"""Compute the 42-dim AMP observation from an IsaacLab articulation + contact sensor.

Layout (matches expert JSON exported by `record_lateral_amp.py`):
    [joint_pos(12, leg-major), root_lin_vel_b(3), root_ang_vel_b(3),
     joint_vel(12, leg-major), foot_pos_local(12, FL/FR/RL/RR x xyz, base frame)]

The discriminator sees concat([s_t, s_{t+1}]), so input_dim = 2 * AMP_OBS_DIM.

foot_pos_local gives the discriminator direct access to the trotting phase
pattern (diagonal leg pairs moving together), which is not recoverable from
joint_pos/vel alone at the discriminator's temporal resolution.

IMPORTANT: foot_pos_local must be rotated into the base frame (not just
translated), matching `record_lateral_amp.py`'s
`_quat_apply_inverse(quat_b, foot_pos_w - root_pos)`. World-frame-translated
foot positions vary with robot heading and let the discriminator trivially
separate policy from expert regardless of actual gait quality.

We use base-frame root velocities so the discriminator is yaw-invariant.
"""

from __future__ import annotations

import torch


def _quat_apply_inverse_wxyz(q_wxyz: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """Rotate v (..., 3) by the inverse of quaternion q (..., 4) in (w, x, y, z) order.

    Matches `record_lateral_amp.py`'s `_quat_apply_inverse`, which consumes
    IsaacLab's native root_quat_w (w, x, y, z). Broadcasts over leading dims,
    e.g. q: (N, 4), v: (N, 4, 3) for 4 feet.
    """
    qw = q_wxyz[..., 0:1]
    qvec = q_wxyz[..., 1:4]
    # Inverse rotation = rotation by conjugate (negate vector part) for unit quats.
    qvec_neg = -qvec
    if qvec_neg.dim() < v.dim():
        qvec_neg = qvec_neg.unsqueeze(-2)
        qw = qw.unsqueeze(-2)
    t = 2.0 * torch.cross(qvec_neg.expand_as(v), v, dim=-1)
    return v + qw * t + torch.cross(qvec_neg.expand_as(v), t, dim=-1)


# Leg-major joint order: [FL, FR, RL, RR] x [hip, thigh, calf]
AMP_JOINT_ORDER = (
    "FL_hip_joint", "FL_thigh_joint", "FL_calf_joint",
    "FR_hip_joint", "FR_thigh_joint", "FR_calf_joint",
    "RL_hip_joint", "RL_thigh_joint", "RL_calf_joint",
    "RR_hip_joint", "RR_thigh_joint", "RR_calf_joint",
)

AMP_OBS_DIM = 12 + 3 + 3 + 12 + 12  # = 42


class AmpObsExtractor:
    """Caches a joint permutation tensor.

    `target_device` is where the returned AMP obs should end up (discriminator
    device). The permutation tensor itself must live on the robot data's device,
    so we keep both and `.to()` only when they differ.
    """

    def __init__(self, robot, contact_sensor, target_device: str | torch.device):
        # Joint permutation.
        joint_names = list(robot.data.joint_names)
        missing = [n for n in AMP_JOINT_ORDER if n not in joint_names]
        if missing:
            raise RuntimeError(
                f"Robot is missing AMP joints {missing}; available: {joint_names}"
            )
        perm = [joint_names.index(n) for n in AMP_JOINT_ORDER]
        robot_device = robot.data.joint_pos.device
        self.perm = torch.tensor(perm, dtype=torch.long, device=robot_device)
        self.robot = robot

        # Foot body indices in leg-major order (FL, FR, RL, RR).
        AMP_FOOT_ORDER = ("FL_foot", "FR_foot", "RL_foot", "RR_foot")
        body_names = list(robot.data.body_names)
        missing_feet = [n for n in AMP_FOOT_ORDER if n not in body_names]
        if missing_feet:
            raise RuntimeError(
                f"Robot is missing AMP foot bodies {missing_feet}; available: {body_names}"
            )
        foot_idx = [body_names.index(n) for n in AMP_FOOT_ORDER]
        self.foot_idx = torch.tensor(foot_idx, dtype=torch.long, device=robot_device)

        self.target_device = torch.device(target_device)
        self._needs_move = self.target_device != robot_device

    def __call__(self) -> torch.Tensor:
        d = self.robot.data
        jp = d.joint_pos[:, self.perm]
        jv = d.joint_vel[:, self.perm]

        # Foot positions in base frame: (N, 4, 3) → (N, 12)
        foot_pos_w = d.body_pos_w[:, self.foot_idx, :]        # (N, 4, 3) world frame
        root_pos_w = d.root_pos_w.unsqueeze(1)                 # (N, 1, 3)
        foot_offset_w = foot_pos_w - root_pos_w                # (N, 4, 3) translated, still world-oriented
        root_quat_w = d.root_quat_w                            # (N, 4) wxyz
        foot_pos_b = _quat_apply_inverse_wxyz(root_quat_w, foot_offset_w)  # (N, 4, 3) rotated into base frame
        foot_pos_local = foot_pos_b.reshape(foot_pos_w.shape[0], -1)  # (N, 12)

        out = torch.cat([jp, d.root_lin_vel_b, d.root_ang_vel_b, jv, foot_pos_local], dim=-1)
        if self._needs_move:
            out = out.to(self.target_device)
        return out
