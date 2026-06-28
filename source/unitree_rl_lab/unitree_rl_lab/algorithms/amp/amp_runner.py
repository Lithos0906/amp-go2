"""AMPOnPolicyRunner: rsl_rl OnPolicyRunner with an AMP discriminator reward.

Subclasses upstream `OnPolicyRunner` and replaces only `learn()` / `save()` /
`load()`. The discriminator is trained with a least-squares GAN objective + R1
gradient penalty on expert samples (Peng et al. 2021).

AMP additions per env step:
    1. Snapshot policy AMP obs before env.step (s).
    2. After env.step, snapshot again (s'). For envs where dones=True we treat
       (s, s') as an episode-boundary transition and skip it.
    3. r_amp = D.predict_reward(norm(s), norm(s'));
       total_reward = task_reward + amp_reward_coef * r_amp.
    4. Push (s, s') into policy replay buffer (masked by dones).

Discriminator update runs once per outer iteration (after PPO update) for
`num_amp_substeps` substeps, sampling equal-sized policy and expert batches.
"""

from __future__ import annotations

import os
import statistics
import time
import torch
from collections import deque

from rsl_rl.runners import OnPolicyRunner
from rsl_rl.utils import store_code_state

from .amp_discriminator import AMPDiscriminator
from .amp_loader import AMPExpertLoader
from .amp_normalizer import RunningMeanStd
from .amp_obs import AMP_OBS_DIM, AmpObsExtractor
from .amp_storage import AMPReplayBuffer


class AMPOnPolicyRunner(OnPolicyRunner):
    """OnPolicyRunner with an AMP discriminator reward bolted in."""

    def __init__(self, env, train_cfg: dict, log_dir: str | None = None, device="cpu",
                 amp_cfg: dict | None = None):
        super().__init__(env, train_cfg, log_dir, device)
        if amp_cfg is None:
            raise ValueError("AMPOnPolicyRunner requires `amp_cfg`.")
        self.amp_cfg = amp_cfg

        base_env = env.unwrapped
        self.base_env = base_env
        robot = base_env.scene["robot"]
        contact_sensor = base_env.scene.sensors["contact_forces"]
        self.amp_extractor = AmpObsExtractor(robot, contact_sensor, target_device=device)

        self.amp_reward_coef = float(amp_cfg.get("amp_reward_coef", 2.0))
        self.amp_flight_coef_scale = float(amp_cfg.get("flight_coef_scale", 0.25))
        self.amp_flight_window = float(amp_cfg.get("flight_window", 0.14))
        self.amp_flight_centers = tuple(amp_cfg.get("flight_centers", (0.43, 0.93)))
        self.amp_flight_period = float(amp_cfg.get("flight_period", 1.0))
        self.amp_replay_capacity = int(amp_cfg.get("replay_capacity", 200_000))
        self.amp_batch_size = int(amp_cfg.get("batch_size", 4096))
        self.amp_num_substeps = int(amp_cfg.get("num_substeps", 1))
        self.amp_grad_pen = float(amp_cfg.get("grad_penalty", 10.0))
        self.amp_lr = float(amp_cfg.get("learning_rate", 5e-5))
        hidden_dims = tuple(amp_cfg.get("hidden_dims", (512, 256)))

        self.amp_discriminator = AMPDiscriminator(
            input_dim=2 * AMP_OBS_DIM, hidden_dims=hidden_dims, device=device
        )
        self.amp_optimizer = torch.optim.Adam(
            self.amp_discriminator.parameters(),
            lr=self.amp_lr,
            weight_decay=1e-4,
        )
        self.amp_normalizer = RunningMeanStd(shape=(AMP_OBS_DIM,), device=device)
        self.amp_replay = AMPReplayBuffer(AMP_OBS_DIM, self.amp_replay_capacity, device=device)
        self.amp_loader = AMPExpertLoader(
            motion_files_glob=amp_cfg["motion_files"],
            device=device,
            time_between_frames=base_env.step_dt,
            synthesize_flight=bool(amp_cfg.get("synthesize_flight", True)),
            flight_period=float(amp_cfg.get("flight_period", 1.0)),
        )

        # warm-up the normalizer with expert statistics so initial discriminator
        # forward passes don't see tiny normalizers
        with torch.no_grad():
            warm = self.amp_loader.s[: min(self.amp_loader.num_pairs, 50_000)]
            self.amp_normalizer.update(warm)

        # running buffers for logging
        self._amp_log = {
            "amp_reward": deque(maxlen=100),
            "amp_coef": deque(maxlen=100),
            "amp_loss": deque(maxlen=100),
            "amp_grad_pen": deque(maxlen=100),
            "amp_d_policy": deque(maxlen=100),
            "amp_d_expert": deque(maxlen=100),
        }

    def _amp_reward_coef_per_env(self) -> torch.Tensor:
        """Lower AMP pressure near intended flight windows.

        First-stage AMP data is grounded, so full AMP weight in KF3/KF7 windows
        fights the flight rewards. Outside those windows AMP keeps the same-side
        rhythm and leg style.
        """
        phase = (self.base_env.episode_length_buf.to(self.device) * self.base_env.step_dt / self.amp_flight_period) % 1.0
        in_window = torch.zeros_like(phase, dtype=torch.bool)
        for center in self.amp_flight_centers:
            dist = torch.abs(phase - float(center))
            dist = torch.minimum(dist, 1.0 - dist)
            in_window |= dist < self.amp_flight_window
        coef = torch.full_like(phase, self.amp_reward_coef)
        coef = torch.where(in_window, coef * self.amp_flight_coef_scale, coef)
        return coef

    # ---------------------------------------------------------------- learn
    def learn(self, num_learning_iterations: int, init_at_random_ep_len: bool = False):  # noqa: C901
        # Initialize writer (same as super).
        if self.log_dir is not None and self.writer is None and not self.disable_logs:
            self.logger_type = self.cfg.get("logger", "tensorboard").lower()
            if self.logger_type == "tensorboard":
                from torch.utils.tensorboard import SummaryWriter
                self.writer = SummaryWriter(log_dir=self.log_dir, flush_secs=10)
            else:
                raise ValueError(
                    f"AMPOnPolicyRunner currently only supports tensorboard logger; got {self.logger_type}"
                )

        if init_at_random_ep_len:
            self.env.episode_length_buf = torch.randint_like(
                self.env.episode_length_buf, high=int(self.env.max_episode_length)
            )

        obs_dict = self.env.get_observations()
        obs = obs_dict["policy"].to(self.device)
        self.train_mode()

        ep_infos: list = []
        rewbuffer = deque(maxlen=100)
        lenbuffer = deque(maxlen=100)
        cur_reward_sum = torch.zeros(self.env.num_envs, dtype=torch.float, device=self.device)
        cur_episode_length = torch.zeros(self.env.num_envs, dtype=torch.float, device=self.device)

        # Snapshot AMP obs once before the loop starts.
        amp_obs_prev = self.amp_extractor()

        start_iter = self.current_learning_iteration
        tot_iter = start_iter + num_learning_iterations
        for it in range(start_iter, tot_iter):
            start = time.time()
            iter_amp_reward = []

            # ----- Rollout -----
            with torch.inference_mode():
                for _ in range(self.num_steps_per_env):
                    actions = self.alg.act(obs_dict)
                    obs_dict, rewards, dones, infos = self.env.step(actions.to(self.env.device))
                    obs = obs_dict["policy"].to(self.device)
                    rewards, dones = rewards.to(self.device), dones.to(self.device)

                    amp_obs_now = self.amp_extractor()
                    # discriminator forward in inference mode, normalized
                    s_n = self.amp_normalizer.normalize(amp_obs_prev)
                    sn_n = self.amp_normalizer.normalize(amp_obs_now)
                    amp_reward = self.amp_discriminator.predict_reward(s_n, sn_n)
                    # zero AMP reward for envs that were reset this step
                    not_done = (~dones.bool()).float()
                    amp_reward = amp_reward * not_done
                    amp_coef = self._amp_reward_coef_per_env()
                    total_rewards = rewards + amp_coef * amp_reward

                    self.alg.process_env_step(obs_dict, total_rewards, dones, infos)

                    # store the (s, s_next) pair only when no reset happened
                    valid = not_done.bool()
                    if valid.any():
                        self.amp_replay.insert(amp_obs_prev[valid], amp_obs_now[valid])

                    amp_obs_prev = amp_obs_now
                    iter_amp_reward.append(amp_reward.mean().item())
                    self._amp_log["amp_coef"].append(amp_coef.mean().item())

                    if self.log_dir is not None:
                        if "episode" in infos:
                            ep_infos.append(infos["episode"])
                        elif "log" in infos:
                            ep_infos.append(infos["log"])
                        cur_reward_sum += total_rewards
                        cur_episode_length += 1
                        new_ids = (dones > 0).nonzero(as_tuple=False)
                        rewbuffer.extend(cur_reward_sum[new_ids][:, 0].cpu().numpy().tolist())
                        lenbuffer.extend(cur_episode_length[new_ids][:, 0].cpu().numpy().tolist())
                        cur_reward_sum[new_ids] = 0
                        cur_episode_length[new_ids] = 0

                stop = time.time()
                collection_time = stop - start
                start = stop

                self.alg.compute_returns(obs_dict)

            # ----- PPO update -----
            loss_dict = self.alg.update()

            # ----- Discriminator update -----
            amp_loss_dict = self._update_discriminator()
            loss_dict.update(amp_loss_dict)
            self._amp_log["amp_reward"].append(
                sum(iter_amp_reward) / max(1, len(iter_amp_reward))
            )

            stop = time.time()
            learn_time = stop - start
            self.current_learning_iteration = it

            if self.log_dir is not None and not self.disable_logs:
                self.log(locals())
                if it % self.save_interval == 0:
                    self.save(os.path.join(self.log_dir, f"model_{it}.pt"))

            ep_infos.clear()
            if it == start_iter and not self.disable_logs:
                git_file_paths = store_code_state(self.log_dir, self.git_status_repos)

        if self.log_dir is not None and not self.disable_logs:
            self.save(os.path.join(self.log_dir, f"model_{self.current_learning_iteration}.pt"))

    # ----------------------------------------------------- discriminator
    def _update_discriminator(self) -> dict:
        if self.amp_replay.size < self.amp_batch_size:
            return {"amp_loss": 0.0, "amp_grad_pen": 0.0,
                    "amp_d_policy": 0.0, "amp_d_expert": 0.0}

        total_loss = total_gp = total_dp = total_de = 0.0
        for _ in range(self.amp_num_substeps):
            policy_s, policy_sn = self.amp_replay.sample(self.amp_batch_size)
            expert_s, expert_sn = self.amp_loader.sample(self.amp_batch_size)

            # update normalizer using expert (and a slow trickle of policy data)
            self.amp_normalizer.update(expert_s)

            policy_s_n = self.amp_normalizer.normalize(policy_s)
            policy_sn_n = self.amp_normalizer.normalize(policy_sn)
            expert_s_n = self.amp_normalizer.normalize(expert_s)
            expert_sn_n = self.amp_normalizer.normalize(expert_sn)

            d_policy = self.amp_discriminator(torch.cat([policy_s_n, policy_sn_n], dim=-1))
            d_expert = self.amp_discriminator(torch.cat([expert_s_n, expert_sn_n], dim=-1))
            # LSGAN: expert -> +1, policy -> -1
            loss_policy = (d_policy + 1.0).pow(2).mean()
            loss_expert = (d_expert - 1.0).pow(2).mean()
            amp_loss = 0.5 * (loss_policy + loss_expert)

            grad_pen = self.amp_discriminator.compute_grad_penalty(
                expert_s_n.detach(), expert_sn_n.detach(), lambda_=self.amp_grad_pen
            )

            total = amp_loss + grad_pen
            self.amp_optimizer.zero_grad()
            total.backward()
            torch.nn.utils.clip_grad_norm_(self.amp_discriminator.parameters(), 1.0)
            self.amp_optimizer.step()

            total_loss += amp_loss.item()
            total_gp += grad_pen.item()
            total_dp += d_policy.mean().item()
            total_de += d_expert.mean().item()

        n = self.amp_num_substeps
        out = {
            "amp_loss": total_loss / n,
            "amp_grad_pen": total_gp / n,
            "amp_d_policy": total_dp / n,
            "amp_d_expert": total_de / n,
        }
        self._amp_log["amp_loss"].append(out["amp_loss"])
        self._amp_log["amp_grad_pen"].append(out["amp_grad_pen"])
        self._amp_log["amp_d_policy"].append(out["amp_d_policy"])
        self._amp_log["amp_d_expert"].append(out["amp_d_expert"])
        return out

    # -------------------------------------------------------------- log
    def log(self, locs: dict, width: int = 80, pad: int = 35):  # noqa: C901
        collection_size = self.num_steps_per_env * self.env.num_envs * self.gpu_world_size
        self.tot_timesteps += collection_size
        self.tot_time += locs["collection_time"] + locs["learn_time"]
        iteration_time = locs["collection_time"] + locs["learn_time"]

        ep_string = ""
        if locs["ep_infos"]:
            for key in locs["ep_infos"][0]:
                infotensor = torch.tensor([], device=self.device)
                for ep_info in locs["ep_infos"]:
                    if key not in ep_info:
                        continue
                    if not isinstance(ep_info[key], torch.Tensor):
                        ep_info[key] = torch.Tensor([ep_info[key]])
                    if len(ep_info[key].shape) == 0:
                        ep_info[key] = ep_info[key].unsqueeze(0)
                    infotensor = torch.cat((infotensor, ep_info[key].to(self.device)))
                value = torch.mean(infotensor)
                if "/" in key:
                    self.writer.add_scalar(key, value, locs["it"])
                    ep_string += f"""{f'{key}:':>{pad}} {value:.4f}\n"""
                else:
                    self.writer.add_scalar("Episode/" + key, value, locs["it"])
                    ep_string += f"""{f'Mean episode {key}:':>{pad}} {value:.4f}\n"""

        mean_std = self.alg.policy.action_std.mean()
        fps = int(collection_size / (locs["collection_time"] + locs["learn_time"]))

        for key, value in locs["loss_dict"].items():
            self.writer.add_scalar(f"Loss/{key}", value, locs["it"])
        self.writer.add_scalar("Loss/learning_rate", self.alg.learning_rate, locs["it"])
        self.writer.add_scalar("Policy/mean_noise_std", mean_std.item(), locs["it"])
        self.writer.add_scalar("Perf/total_fps", fps, locs["it"])
        self.writer.add_scalar("Perf/collection_time", locs["collection_time"], locs["it"])
        self.writer.add_scalar("Perf/learning_time", locs["learn_time"], locs["it"])

        # AMP-specific scalars
        for k, buf in self._amp_log.items():
            if len(buf) > 0:
                self.writer.add_scalar(f"AMP/{k}", buf[-1], locs["it"])
        self.writer.add_scalar("AMP/replay_size", self.amp_replay.size, locs["it"])

        if len(locs["rewbuffer"]) > 0:
            self.writer.add_scalar("Train/mean_reward", statistics.mean(locs["rewbuffer"]), locs["it"])
            self.writer.add_scalar("Train/mean_episode_length", statistics.mean(locs["lenbuffer"]), locs["it"])

        header = f" \033[1m Learning iteration {locs['it']}/{locs['tot_iter']} \033[0m "
        log_string = (
            f"""{'#' * width}\n"""
            f"""{header.center(width, ' ')}\n\n"""
            f"""{'Computation:':>{pad}} {fps:.0f} steps/s (collection: {locs['collection_time']:.3f}s,"""
            f""" learning {locs['learn_time']:.3f}s)\n"""
            f"""{'Mean action noise std:':>{pad}} {mean_std.item():.2f}\n"""
        )
        for key, value in locs["loss_dict"].items():
            log_string += f"""{f'Mean {key} loss:':>{pad}} {value:.4f}\n"""
        if len(locs["rewbuffer"]) > 0:
            log_string += f"""{'Mean total reward:':>{pad}} {statistics.mean(locs['rewbuffer']):.2f}\n"""
            log_string += f"""{'Mean episode length:':>{pad}} {statistics.mean(locs['lenbuffer']):.2f}\n"""
        log_string += f"""{'AMP replay size:':>{pad}} {self.amp_replay.size}\n"""
        if len(self._amp_log["amp_reward"]) > 0:
            log_string += f"""{'AMP reward (raw):':>{pad}} {self._amp_log['amp_reward'][-1]:.4f}\n"""
        if len(self._amp_log["amp_d_expert"]) > 0:
            log_string += (
                f"""{'AMP D(expert)/D(policy):':>{pad}}"""
                f""" {self._amp_log['amp_d_expert'][-1]:.3f} / {self._amp_log['amp_d_policy'][-1]:.3f}\n"""
            )
        log_string += ep_string
        log_string += (
            f"""{'-' * width}\n"""
            f"""{'Total timesteps:':>{pad}} {self.tot_timesteps}\n"""
            f"""{'Iteration time:':>{pad}} {iteration_time:.2f}s\n"""
            f"""{'Time elapsed:':>{pad}} {time.strftime("%H:%M:%S", time.gmtime(self.tot_time))}\n"""
        )
        print(log_string)

    # ------------------------------------------------------- save / load
    def save(self, path: str, infos=None):
        super().save(path, infos)
        # Patch the checkpoint with AMP fields
        ckpt = torch.load(path, weights_only=False)
        ckpt["amp_discriminator_state_dict"] = self.amp_discriminator.state_dict()
        ckpt["amp_optimizer_state_dict"] = self.amp_optimizer.state_dict()
        ckpt["amp_normalizer_state_dict"] = self.amp_normalizer.state_dict()
        torch.save(ckpt, path)

    def load(self, path: str, load_optimizer: bool = True):
        infos = super().load(path, load_optimizer=load_optimizer)
        ckpt = torch.load(path, weights_only=False)
        if "amp_discriminator_state_dict" in ckpt:
            try:
                self.amp_discriminator.load_state_dict(ckpt["amp_discriminator_state_dict"])
                if load_optimizer:
                    self.amp_optimizer.load_state_dict(ckpt["amp_optimizer_state_dict"])
                self.amp_normalizer.load_state_dict(ckpt["amp_normalizer_state_dict"])
                print("[AMPOnPolicyRunner] loaded discriminator + normalizer from checkpoint")
            except (RuntimeError, KeyError) as e:
                # Most common cause: AMP_OBS_DIM changed across runs (e.g. 30 -> 34
                # when foot_contact was added). Keep the freshly-initialized
                # discriminator and let it learn from scratch.
                print(
                    f"[AMPOnPolicyRunner] AMP state dim mismatch ({e}); "
                    f"keeping fresh discriminator. Policy weights still loaded."
                )
        else:
            print("[AMPOnPolicyRunner] checkpoint has no AMP fields; starting discriminator from scratch")
        return infos

    def train_mode(self):
        super().train_mode()
        self.amp_discriminator.train()

    def eval_mode(self):
        super().eval_mode()
        self.amp_discriminator.eval()
