"""Expert AMP frame loader for the JSON clips produced by record_lateral_amp.py.

Each clip is a JSON dict with keys:
    FrameDuration: seconds between consecutive frames (matches env.step_dt)
    MotionWeight: per-clip sampling weight
    Frames: list[list[float]], each inner list is the 65-dim AMP frame
        layout = [root_pos(3), root_quat_xyzw(4), joint_pos(12, leg-major),
                  toe_pos_local(12), lin_vel_w(3), ang_vel_w(3),
                  joint_vel(12, leg-major), toe_vel_local(12),
                  foot_contact(4, FL/FR/RL/RR as 0/1)]

We only need the 42-dim AMP state for the discriminator:
    [joint_pos(12), root_lin_vel_b(3), root_ang_vel_b(3), joint_vel(12),
     toe_pos_local(12)]

Recorded velocities are world-frame; we rotate into base frame using the
recorded quaternion.

First-stage expert clips do not contain real flight. We intentionally ignore
foot_contact and base height so AMP acts as a style/rhythm prior only. Flight is
driven by explicit task rewards.
"""

from __future__ import annotations

import glob
import json
import os
import torch


# Frame indexing inside one expert frame (matches record_lateral_amp.py).
ROOT_POS_S, ROOT_POS_E = 0, 3
ROOT_ROT_S, ROOT_ROT_E = 3, 7          # quat (x, y, z, w)
JOINT_POS_S, JOINT_POS_E = 7, 19       # 12
TOE_POS_S, TOE_POS_E = 19, 31          # 12
LIN_VEL_S, LIN_VEL_E = 31, 34          # world-frame
ANG_VEL_S, ANG_VEL_E = 34, 37          # world-frame
JOINT_VEL_S, JOINT_VEL_E = 37, 49      # 12
TOE_VEL_S, TOE_VEL_E = 49, 61          # 12
FOOT_CONTACT_S, FOOT_CONTACT_E = 61, 65  # 4 (FL/FR/RL/RR)
FRAME_DIM = 65

# Default synthesized-flight phase windows (center, half-width).
# KF3=0.43, KF7=0.93 with ±0.06 = covers the intended flight transitions.
DEFAULT_FLIGHT_WINDOWS = ((0.43, 0.06), (0.93, 0.06))


def _quat_rotate_inverse_xyzw(q_xyzw: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """Rotate v by inverse of quaternion (x, y, z, w)."""
    qx, qy, qz, qw = q_xyzw[..., 0:1], q_xyzw[..., 1:2], q_xyzw[..., 2:3], q_xyzw[..., 3:4]
    neg = torch.cat([-qx, -qy, -qz], dim=-1)
    t = 2.0 * torch.cross(neg, v, dim=-1)
    return v + qw * t + torch.cross(neg, t, dim=-1)


class AMPExpertLoader:
    """Pre-loads all expert (s_t, s_{t+1}) pairs into one tensor on `device`.

    Each clip contributes (T-1) pairs. Sampling is uniform over all pairs
    weighted by `MotionWeight`. Discriminator sees ~50k-1M pairs total.

    Args:
        motion_files_glob: glob pattern for clip JSON files
        device: torch device for resident tensors
        time_between_frames: env.step_dt (used to convert frame index -> phase)
        synthesize_flight: kept for CLI compatibility; ignored by the 30-dim loader
        flight_period: gait period for phase computation (default 1.0 s)
        flight_windows: list of (center, half_width) pairs in normalized phase
    """

    def __init__(
        self,
        motion_files_glob: str,
        device: str | torch.device,
        time_between_frames: float,
        synthesize_flight: bool = True,
        flight_period: float = 1.0,
        flight_windows=DEFAULT_FLIGHT_WINDOWS,
    ):
        files = sorted(glob.glob(motion_files_glob))
        if not files:
            raise RuntimeError(f"No expert motion files matched: {motion_files_glob}")
        self.device = device
        self.time_between_frames = float(time_between_frames)
        self.synthesize_flight = synthesize_flight
        self.flight_period = float(flight_period)
        self.flight_windows = tuple(flight_windows)

        s_list: list[torch.Tensor] = []
        s_next_list: list[torch.Tensor] = []
        weight_list: list[float] = []
        total_pairs = 0

        for path in files:
            with open(path, "r") as f:
                clip = json.load(f)
            frames = torch.tensor(clip["Frames"], dtype=torch.float32, device=device)
            if frames.shape[1] not in (61, 65):
                raise RuntimeError(
                    f"{path}: expected frame dim 61 or 65, got {frames.shape[1]}"
                )
            frame_dt = float(clip["FrameDuration"])
            if abs(frame_dt - self.time_between_frames) > 1e-4:
                print(
                    f"[AMPExpertLoader] WARN {os.path.basename(path)} dt={frame_dt} "
                    f"differs from env step_dt={self.time_between_frames}"
                )

            s = self._frames_to_amp_state(frames)            # (T, 42)
            s_pair = s[:-1]
            s_next_pair = s[1:]
            s_list.append(s_pair)
            s_next_list.append(s_next_pair)
            weight = float(clip.get("MotionWeight", 1.0))
            weight_list.extend([weight] * s_pair.shape[0])
            total_pairs += s_pair.shape[0]
            print(
                f"[AMPExpertLoader] loaded {os.path.basename(path)}: "
                f"{frames.shape[0]} frames -> {s_pair.shape[0]} pairs"
            )

        self.s = torch.cat(s_list, dim=0)
        self.s_next = torch.cat(s_next_list, dim=0)
        weights = torch.tensor(weight_list, dtype=torch.float32, device=device)
        self.weights = weights / weights.sum()
        self.num_pairs = self.s.shape[0]
        self.obs_dim = self.s.shape[1]
        if synthesize_flight:
            print("[AMPExpertLoader] NOTE: synthesize_flight is ignored because AMP obs excludes foot_contact.")
        print(
            f"[AMPExpertLoader] total {self.num_pairs} expert pairs from {len(files)} clips, "
            f"obs_dim={self.obs_dim}"
        )

    def _frames_to_amp_state(self, frames: torch.Tensor) -> torch.Tensor:
        joint_pos = frames[:, JOINT_POS_S:JOINT_POS_E]
        joint_vel = frames[:, JOINT_VEL_S:JOINT_VEL_E]
        lin_vel_w = frames[:, LIN_VEL_S:LIN_VEL_E]
        ang_vel_w = frames[:, ANG_VEL_S:ANG_VEL_E]
        quat_xyzw = frames[:, ROOT_ROT_S:ROOT_ROT_E]
        lin_vel_b = _quat_rotate_inverse_xyzw(quat_xyzw, lin_vel_w)
        ang_vel_b = _quat_rotate_inverse_xyzw(quat_xyzw, ang_vel_w)
        # toe_pos_local is already in base frame (recorded relative to root).
        # Available in both 61-dim and 65-dim clips at index 19:31.
        toe_pos_local = frames[:, TOE_POS_S:TOE_POS_E]
        return torch.cat([joint_pos, lin_vel_b, ang_vel_b, joint_vel, toe_pos_local], dim=-1)

    def sample(self, batch_size: int) -> tuple[torch.Tensor, torch.Tensor]:
        idx = torch.multinomial(self.weights, batch_size, replacement=True)
        return self.s[idx], self.s_next[idx]
