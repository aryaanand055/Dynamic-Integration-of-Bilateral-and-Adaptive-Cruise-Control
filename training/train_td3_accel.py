import os
import sys
import time
import json
from pathlib import Path
import argparse
import numpy as np
import torch
import gymnasium as gym
from stable_baselines3 import TD3
from stable_baselines3.common.noise import OrnsteinUhlenbeckActionNoise
from stable_baselines3.common.vec_env import VecMonitor, VecNormalize
from stable_baselines3.common.callbacks import CheckpointCallback, BaseCallback, CallbackList

# Ensure project root is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
from simulation.config import load_td3

from env.accel_traffic_env import AccelTrafficEnv
from simulation.config import MODELS_DIR, TENSORBOARD_DIR, LOGS_DIR, resolve_model_path

class TrainingProgressCallback(BaseCallback):
    """Callback to periodically log training telemetry and dump progress updates."""
    def __init__(self, check_freq: int = 500, log_path=LOGS_DIR / "training_progress.json", verbose: int = 1):
        super().__init__(verbose)
        self.check_freq = check_freq
        self.log_path = Path(log_path)
        self.start_time = None
        self.history = []

    def _on_training_start(self) -> None:
        self.start_time = time.time()
        self.history = []
        try:
            with open(self.log_path, "w") as f:
                json.dump([], f)
        except Exception:
            pass

    def _on_step(self) -> bool:
        if self.n_calls % self.check_freq == 0:
            elapsed = time.time() - (self.start_time or time.time())
            fps = int(self.n_calls / max(elapsed, 1e-3))
            ep_rew_mean = None
            if len(self.model.ep_info_buffer) > 0:
                ep_rew_mean = float(np.mean([ep_info["r"] for ep_info in self.model.ep_info_buffer]))
            
            total_ts = getattr(self.model, "_total_timesteps", 600000)
            progress_pct = round((self.num_timesteps / max(total_ts, 1)) * 100, 1)

            record = {
                "step": int(self.num_timesteps),
                "total_timesteps": int(total_ts),
                "progress_pct": progress_pct,
                "elapsed_sec": round(elapsed, 1),
                "fps": fps,
                "ep_rew_mean": round(ep_rew_mean, 2) if ep_rew_mean is not None else None,
            }
            self.history.append(record)
            try:
                with open(self.log_path, "w") as f:
                    json.dump(self.history, f, indent=2)
            except Exception:
                pass
            print(f"[PROGRESS] Step {self.num_timesteps}/{total_ts} ({progress_pct}%) | FPS: {fps} | Mean Reward: {record['ep_rew_mean']} | Elapsed: {record['elapsed_sec']}s", flush=True)
        return True

class ActionNoiseDecayCallback(BaseCallback):
    """Linearly decays action noise sigma over training progress to ensure smooth convergence."""
    def __init__(self, initial_sigma: float = 0.30, final_sigma: float = 0.03, total_timesteps: int = 500000, verbose: int = 0):
        super().__init__(verbose)
        self.initial_sigma = initial_sigma
        self.final_sigma = final_sigma
        self.total_timesteps = total_timesteps

    def _on_step(self) -> bool:
        frac = min(1.0, self.num_timesteps / max(self.total_timesteps, 1))
        current_sigma = self.initial_sigma + frac * (self.final_sigma - self.initial_sigma)
        if hasattr(self.model, "action_noise") and self.model.action_noise is not None:
            act_noise = self.model.action_noise
            if hasattr(act_noise, "noises"):
                for n in act_noise.noises:
                    if hasattr(n, "_sigma"):
                        n._sigma = current_sigma * np.ones_like(n._sigma)
            if hasattr(act_noise, "base_noise") and hasattr(act_noise.base_noise, "_sigma"):
                act_noise.base_noise._sigma = current_sigma * np.ones_like(act_noise.base_noise._sigma)
            if hasattr(act_noise, "_sigma"):
                act_noise._sigma = current_sigma * np.ones_like(act_noise._sigma)
        return True

class CurriculumProgressCallback(BaseCallback):
    """Updates AccelTrafficEnv curriculum progress fraction in [0, 1] for progressive delay/noise sampling."""
    def __init__(self, raw_env, total_timesteps: int = 500000, verbose: int = 0):
        super().__init__(verbose)
        self.raw_env = raw_env
        self.total_timesteps = max(1, int(total_timesteps))

    def _on_step(self) -> bool:
        if hasattr(self.raw_env, "set_training_progress"):
            self.raw_env.set_training_progress(self.num_timesteps / self.total_timesteps)
        return True

class CriticWarmupCallback(BaseCallback):
    """Freezes actor optimizer updates during initial critic warmup on fine-tuning to prevent early Q-shock."""
    def __init__(self, warmup_until: int = 45000, verbose: int = 0):
        super().__init__(verbose)
        self.warmup_until = int(warmup_until)
        self._orig_actor_step = None
        self._frozen = False

    def _on_training_start(self) -> None:
        if self.warmup_until > 0 and hasattr(self.model, "actor") and hasattr(self.model.actor, "optimizer"):
            self._orig_actor_step = self.model.actor.optimizer.step
            self.model.actor.optimizer.step = lambda *args, **kwargs: None
            self._frozen = True

    def _on_step(self) -> bool:
        if self._frozen and self.num_timesteps >= self.warmup_until:
            if self._orig_actor_step is not None:
                self.model.actor.optimizer.step = self._orig_actor_step
            self._frozen = False
            print(f"[WARMUP COMPLETE] Unfroze actor optimizer at step {self.num_timesteps}", flush=True)
        return True

    def _on_training_end(self) -> None:
        if self._frozen and self._orig_actor_step is not None:
            self.model.actor.optimizer.step = self._orig_actor_step
            self._frozen = False

class SafePriorAnchorCallback(BaseCallback):
    """
    Preserves the base model's emergency-braking manifold (vr <= -1.8, ef <= -0.5)
    and wide cut-out catch-up manifold (or full non-wave manifolds when preserve_base=True)
    during RL fine-tuning so sparse OOD rollouts and heavy noise cannot erase them.
    """
    def __init__(self, orig_actor, warmup_until: int = 25000, lr: float = 8e-5, obs_dim: int = 6, seed: int = 42, preserve_base: bool = False, calm_actor=None, tier3_prior: bool = False, verbose: int = 0):
        super().__init__(verbose)
        self.orig_actor = orig_actor.eval() if orig_actor is not None else None
        for p in (self.orig_actor.parameters() if self.orig_actor is not None else []):
            p.requires_grad_(False)
        self.calm_actor = calm_actor.eval() if calm_actor is not None else self.orig_actor
        for p in (self.calm_actor.parameters() if self.calm_actor is not None else []):
            p.requires_grad_(False)
        self.orig_obs_dim = int(self.orig_actor.mu[0].in_features) if self.orig_actor is not None else int(obs_dim)
        self.warmup_until = int(warmup_until)
        self.obs_dim = int(obs_dim)
        self.preserve_base = bool(preserve_base)
        self.tier3_prior = bool(tier3_prior)
        self.rng = np.random.default_rng(seed + 13)
        self.lr = float(lr)
        self._opt = None

    def _on_training_start(self) -> None:
        if hasattr(self.model, "actor"):
            self._opt = torch.optim.Adam(self.model.actor.parameters(), lr=self.lr)
            if self.orig_actor is not None:
                self.orig_actor.to(self.model.device)
            if self.calm_actor is not None:
                self.calm_actor.to(self.model.device)

    def _pad_obs(self, obs_6: np.ndarray, mode: str) -> np.ndarray:
        if self.obs_dim == 6:
            return obs_6
        n = obs_6.shape[0]
        obs_full = np.zeros((n, self.obs_dim), dtype=np.float32)
        obs_full[:, :6] = obs_6
        if self.obs_dim >= 9 and mode == "emg":
            obs_full[:, 6] = self.rng.uniform(-2.0, 0.0, size=n)
            obs_full[:, 7] = self.rng.uniform(-2.0, 0.5, size=n)
        return obs_full

    def _on_step(self) -> bool:
        if self.obs_dim not in (6, 9) or self.orig_actor is None or self._opt is None or self.num_timesteps < self.warmup_until:
            return True
        device = self.model.device
        rng = self.rng
        # 1. Emergency closure anchor from calm/safety reference
        n_emg = 64
        des_e = rng.uniform(6.0, 26.0, size=n_emg)
        ef_e = rng.uniform(-15.0, -0.5 if self.obs_dim == 9 else -1.0, size=n_emg)
        vr_e = rng.uniform(-12.0, -1.8 if self.obs_dim == 9 else -0.2, size=n_emg)
        ae_e = rng.uniform(-4.5, 0.5, size=n_emg)
        emg_obs_6 = np.zeros((n_emg, 6), dtype=np.float32)
        emg_obs_6[:, 0] = ae_e / 2.0
        emg_obs_6[:, 1] = ef_e / 10.0
        emg_obs_6[:, 2] = vr_e / 4.0
        emg_obs_6[:, 3] = rng.uniform(-0.5, 0.5, size=n_emg)
        emg_obs_6[:, 4] = rng.uniform(-0.5, 0.5, size=n_emg)
        emg_obs_6[:, 5] = np.clip(ef_e / des_e, -1.0, 0.0) / 0.5
        emg_obs = self._pad_obs(emg_obs_6, "emg")

        # 2. Wide-gap / cut-out catch-up manifold (ef >= 10m or ratio >= 0.90)
        n_w = 64
        des_w = rng.uniform(6.0, 26.0, size=n_w)
        half = n_w // 2
        ef_w1 = rng.uniform(11.0 if self.preserve_base else 10.0, 45.0, size=half)
        ef_w2 = np.clip(rng.uniform(0.95 if self.preserve_base else 0.90, 2.0, size=n_w - half) * des_w[half:], 6.0, 45.0)
        ef_w = np.concatenate([ef_w1, ef_w2])
        vr_w = rng.uniform(-1.0, 6.5, size=n_w)
        ae_w = rng.uniform(-1.5, 2.0, size=n_w)
        w_obs_6 = np.zeros((n_w, 6), dtype=np.float32)
        w_obs_6[:, 0] = ae_w / 2.0
        w_obs_6[:, 1] = ef_w / 10.0
        w_obs_6[:, 2] = vr_w / 4.0
        w_obs_6[:, 5] = np.clip(ef_w / des_w, 0.5, 2.0) / 0.5
        w_obs = self._pad_obs(w_obs_6, "wide")
        a_w_phys = np.clip(0.09 * ef_w + 0.32 * vr_w - 0.12 * ae_w, -0.8, 2.2)

        t_emg = torch.tensor(emg_obs, dtype=torch.float32, device=device)
        t_w = torch.tensor(w_obs, dtype=torch.float32, device=device)
        t_z = torch.zeros((1, self.obs_dim), dtype=torch.float32, device=device)
        t_emg_orig = torch.tensor(emg_obs_6, dtype=torch.float32, device=device) if self.orig_obs_dim == 6 else t_emg
        t_w_orig = torch.tensor(w_obs_6, dtype=torch.float32, device=device) if self.orig_obs_dim == 6 else t_w
        with torch.no_grad():
            t_emg_y = self.orig_actor(t_emg_orig)
            if self.preserve_base:
                t_w_y = self.orig_actor(t_w_orig)
            else:
                t_w_y = torch.tensor((a_w_phys / 5.0).astype(np.float32).reshape(-1, 1), dtype=torch.float32, device=device)

        pred_emg = self.model.actor(t_emg)
        pred_w = self.model.actor(t_w)
        pred_z = self.model.actor(t_z)
        # Only pull up under-braking relative to base model (preserve equal or stronger braking)
        emg_deficit = torch.clamp(pred_emg - t_emg_y, min=0.0)
        loss = 2.0 * torch.mean(emg_deficit ** 2) + (2.0 if self.preserve_base else 1.0) * torch.mean((pred_w - t_w_y) ** 2) + 0.5 * torch.mean(pred_z ** 2)
        if self.preserve_base:
            if self.obs_dim == 9:
                n_c = 64
                des_c = rng.uniform(8.0, 26.0, size=n_c)
                ef_c = rng.uniform(-1.2 if self.tier3_prior else -1.5, 1.2 if self.tier3_prior else 1.5, size=n_c)
                vr_c = rng.uniform(-0.35 if self.tier3_prior else -0.45, 0.35 if self.tier3_prior else 0.45, size=n_c)
                ae_c = rng.uniform(-0.3 if self.tier3_prior else -0.4, 0.3 if self.tier3_prior else 0.4, size=n_c)
                c_obs_6 = np.zeros((n_c, 6), dtype=np.float32)
                c_obs_6[:, 0] = ae_c / 2.0
                c_obs_6[:, 1] = ef_c / 10.0
                c_obs_6[:, 2] = vr_c / 4.0
                c_obs_6[:, 3] = rng.uniform(-0.4, 0.4, size=n_c)
                c_obs_6[:, 4] = rng.uniform(-0.3, 0.3, size=n_c)
                c_obs_6[:, 5] = np.clip(ef_c / des_c, -1.0, 1.0) / 0.5
                c_obs = self._pad_obs(c_obs_6, "calm")
                t_c = torch.tensor(c_obs, dtype=torch.float32, device=device)
                t_c_orig = torch.tensor(c_obs_6, dtype=torch.float32, device=device) if self.orig_obs_dim == 6 else t_c
                with torch.no_grad():
                    t_c_y = self.calm_actor(t_c_orig)
                loss = loss + 0.6 * torch.mean((self.model.actor(t_c) - t_c_y) ** 2)
                if self.tier3_prior and self.orig_obs_dim == 9:
                    n_t3 = 64
                    des_t = rng.uniform(8.0, 26.0, size=n_t3)
                    ef_t = rng.uniform(-3.5, 10.0, size=n_t3)
                    t3_obs = np.zeros((n_t3, 9), dtype=np.float32)
                    t3_obs[:, 0] = rng.uniform(-2.0, 2.0, size=n_t3) / 2.0
                    t3_obs[:, 1] = ef_t / 10.0
                    t3_obs[:, 2] = rng.uniform(-2.2, 2.2, size=n_t3) / 4.0
                    t3_obs[:, 3] = rng.uniform(-2.0, 2.0, size=n_t3) / 10.0
                    t3_obs[:, 4] = rng.uniform(0.0, 1.0, size=n_t3) / 4.0
                    t3_obs[:, 5] = np.clip(ef_t / des_t, -1.0, 2.0) / 0.5
                    t3_obs[:, 6] = rng.uniform(-1.8, 1.8, size=n_t3) / 2.5
                    t3_obs[:, 7] = rng.uniform(-2.5, 2.5, size=n_t3) / 3.0
                    t3_obs[:, 8] = rng.uniform(-1.5, 1.5, size=n_t3) / 1.5
                    t_t3 = torch.tensor(t3_obs, dtype=torch.float32, device=device)
                    with torch.no_grad():
                        t_t3_y = self.orig_actor(t_t3)
                    loss = loss + 0.8 * torch.mean((self.model.actor(t_t3) - t_t3_y) ** 2)
            else:
                # 6D calm highD + Zhu equilibrium core + one-sided upswing anchor
                n_c = 64
                des_c = rng.uniform(14.0, 26.0, size=n_c)
                ef_c = rng.uniform(-1.5, 1.5, size=n_c)
                vr_c = rng.uniform(-0.55, 0.55, size=n_c)
                ae_c = rng.uniform(-0.55, 0.55, size=n_c)
                c_obs = np.zeros((n_c, 6), dtype=np.float32)
                c_obs[:, 0] = ae_c / 2.0
                c_obs[:, 1] = ef_c / 10.0
                c_obs[:, 2] = vr_c / 4.0
                c_obs[:, 3] = rng.uniform(-0.5, 0.5, size=n_c)
                c_obs[:, 4] = rng.uniform(-0.4, 0.4, size=n_c)
                c_obs[:, 5] = np.clip(ef_c / des_c, -1.0, 1.0) / 0.5

                n_u = 32
                des_u = rng.uniform(15.0, 25.0, size=n_u)
                ef_u = rng.uniform(1.5, 6.0, size=n_u)
                vr_u = rng.uniform(1.5, 3.0, size=n_u)
                ae_u = rng.uniform(-0.2, 1.2, size=n_u)
                u_obs = np.zeros((n_u, 6), dtype=np.float32)
                u_obs[:, 0] = ae_u / 2.0
                u_obs[:, 1] = ef_u / 10.0
                u_obs[:, 2] = vr_u / 4.0
                u_obs[:, 5] = np.clip(ef_u / des_u, 0.0, 1.0) / 0.5

                t_c = torch.tensor(c_obs, dtype=torch.float32, device=device)
                t_u = torch.tensor(u_obs, dtype=torch.float32, device=device)
                with torch.no_grad():
                    t_c_y = self.calm_actor(t_c)
                    t_u_y = self.orig_actor(t_u)
                upswing_deficit = torch.clamp(t_u_y - self.model.actor(t_u), min=0.0)
                loss = loss + 1.2 * torch.mean((self.model.actor(t_c) - t_c_y) ** 2) + 0.8 * torch.mean(upswing_deficit ** 2)
        self._opt.zero_grad()
        loss.backward()
        self._opt.step()
        return True

def get_next_run_id(log_dir=TENSORBOARD_DIR, models_dir=MODELS_DIR, prefix="TD3"):
    """Auto-detect the next run number based on existing tensorboard logs and saved models."""
    existing = []
    log_path = Path(log_dir)
    if log_path.exists():
        for item in log_path.iterdir():
            if item.is_dir() and item.name.startswith(f"{prefix}_"):
                try:
                    num = int(item.name.split("_")[1])
                    existing.append(num)
                except (ValueError, IndexError):
                    pass
    models_path = Path(models_dir)
    if models_path.exists():
        for item in models_path.iterdir():
            if item.name.startswith(f"{prefix}_"):
                try:
                    stem = item.stem.split(".")[0]
                    num = int(stem.split("_")[1])
                    existing.append(num)
                except (ValueError, IndexError):
                    pass
    next_num = max(existing, default=0) + 1
    return f"{prefix}_{next_num}"

def calibrate_zero_drift(model, obs_dim=6):
    """
    Analytically calibrates the actor's output bias so that a(0) == 0.00000000 m/s^2.
    Ensures zero acceleration drift at exact equilibrium.
    """
    zeros_obs = torch.zeros((1, obs_dim), dtype=torch.float32, device=model.device)
    with torch.no_grad():
        x = zeros_obs
        for i in range(len(model.actor.mu) - 2):
            x = model.actor.mu[i](x)
        last_linear_idx = len(model.actor.mu) - 2
        pre_bias = torch.matmul(x, model.actor.mu[last_linear_idx].weight.t())
        model.actor.mu[last_linear_idx].bias.copy_(-pre_bias.squeeze())
        calib_act = model.actor(zeros_obs).item()
        print(f"Equilibrium analytical calibration verified: a(0) = {calib_act:+.8f} m/s^2")
    return model

def calibrate_wide_gap_prior(model, obs_dim=6, steps=150, seed=42):
    """
    Replaces saturated negative OOD extrapolations on wide cut-out gaps (front_gap_err > +15m)
    via supervised distillation, preserving in-domain TD3_69 behavior while unsaturating tanh
    so RL fine-tuning can optimize wide-gap catch-up within canonical 6D observations.
    """
    if obs_dim != 6:
        return model
    import copy
    rng = np.random.default_rng(seed)
    orig_actor = copy.deepcopy(model.actor).eval()
    opt = torch.optim.Adam(model.actor.parameters(), lr=5e-4)
    model.actor.train()
    for _ in range(steps):
        n_in, n_ood = 256, 160
        desired_in = rng.uniform(6.0, 26.0, size=n_in)
        ef_in = rng.uniform(-15.0, 11.5, size=n_in)
        # Anchor entire in-domain region (ef <= 11.5m AND ratio <= 0.92) tightly to TD3_69
        ef_in = np.minimum(ef_in, 0.92 * desired_in)
        in_obs = np.zeros((n_in, 6), dtype=np.float32)
        in_obs[:, 0] = rng.uniform(-2.5, 1.5, size=n_in)
        in_obs[:, 1] = ef_in / 10.0
        in_obs[:, 2] = rng.uniform(-3.0, 2.0, size=n_in)
        in_obs[:, 3] = rng.uniform(-1.0, 1.0, size=n_in)
        in_obs[:, 4] = rng.uniform(-1.0, 1.0, size=n_in)
        in_obs[:, 5] = np.clip(ef_in / desired_in, -1.0, 1.0) / 0.5

        desired_ood = rng.uniform(6.0, 26.0, size=n_ood)
        # Cover BOTH high-speed wide ef (> 12m) AND low-speed high ratio (> 0.95) gaps uniformly
        half = n_ood // 2
        ef_m_wide = rng.uniform(12.0, 45.0, size=half)
        ratio_low = rng.uniform(0.95, 2.0, size=n_ood - half)
        ef_m_low = np.clip(ratio_low * desired_ood[half:], 6.0, 45.0)
        ef_m = np.concatenate([ef_m_wide, ef_m_low])
        vr_ms = rng.uniform(-2.0, 6.5, size=n_ood)
        ae_ms2 = rng.uniform(-1.5, 2.0, size=n_ood)
        ood_obs = np.zeros((n_ood, 6), dtype=np.float32)
        ood_obs[:, 0] = ae_ms2 / 2.0
        ood_obs[:, 1] = ef_m / 10.0
        ood_obs[:, 2] = vr_ms / 4.0
        ood_obs[:, 5] = np.clip(ef_m / desired_ood, 0.6, 2.0) / 0.5
        a_target_phys = np.clip(0.08 * ef_m + 0.30 * vr_ms - 0.12 * ae_ms2, -1.2, 2.2)
        ood_target = (a_target_phys / 5.0).astype(np.float32).reshape(-1, 1)

        t_in = torch.tensor(in_obs, dtype=torch.float32, device=model.device)
        t_ood = torch.tensor(ood_obs, dtype=torch.float32, device=model.device)
        t_ood_y = torch.tensor(ood_target, dtype=torch.float32, device=model.device)
        with torch.no_grad():
            t_in_y = orig_actor(t_in)

        pred_in = model.actor(t_in)
        pred_ood = model.actor(t_ood)
        loss = 16.0 * torch.mean((pred_in - t_in_y) ** 2) + torch.mean((pred_ood - t_ood_y) ** 2)
        opt.zero_grad()
        loss.backward()
        opt.step()

    model.actor.eval()
    calibrate_zero_drift(model, obs_dim=obs_dim)
    if hasattr(model, "actor_target"):
        model.actor_target.load_state_dict(model.actor.state_dict())
    print("Pre-fine-tune wide-gap prior unsaturated (ef in [+15, +45]m initialized cleanly).", flush=True)
    return model


def calibrate_tier3_prior(model, obs_dim=9, steps=1000, seed=42):
    """
    Seeds Tier-3 causal phase-lead (a_front_est, dv_dot_est) and symmetric smooth rear-consensus
    sensitivities into cols 6..8 via supervised distillation before RL fine-tuning, while strictly
    preserving emergency braking, wide-gap catch-up, rear decoupling, and equilibrium zero-drift.
    """
    if obs_dim != 9:
        return model
    import copy
    rng = np.random.default_rng(seed + 99)
    orig_actor = copy.deepcopy(model.actor).eval()
    opt = torch.optim.Adam(model.actor.parameters(), lr=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=2e-4)
    model.actor.train()
    stds = np.array([2.0, 10.0, 4.0, 10.0, 4.0, 0.5, 2.5, 3.0, 1.5], dtype=np.float32)

    for _ in range(steps):
        n_w = 256
        des_w = rng.uniform(8.0, 26.0, size=n_w)
        ef_w = rng.uniform(-3.8, 12.0, size=n_w)
        vr_w = rng.uniform(-2.6, 2.6, size=n_w)
        ae_w = rng.uniform(-2.2, 2.2, size=n_w)
        af_w = rng.uniform(-1.9, 1.9, size=n_w)
        dvd_w = rng.uniform(-2.5, 2.5, size=n_w)
        rb_w = rng.uniform(-1.5, 1.5, size=n_w)

        raw_w = np.zeros((n_w, 9), dtype=np.float32)
        raw_w[:, 0] = ae_w
        raw_w[:, 1] = ef_w
        raw_w[:, 2] = vr_w
        raw_w[:, 3] = rng.uniform(-2.0, 2.0, size=n_w)
        raw_w[:, 4] = rng.uniform(0.0, 1.0, size=n_w)
        raw_w[:, 5] = np.clip(ef_w / des_w, -1.0, 2.0)
        raw_w[:, 6] = af_w
        raw_w[:, 7] = dvd_w
        raw_w[:, 8] = rb_w
        obs_w = raw_w / stds
        obs_w_zero678 = obs_w.copy()
        obs_w_zero678[:, 6:] = 0.0

        w_safe = (
            np.clip((ef_w + 4.5) / 2.5, 0.0, 1.0)
            * np.clip((vr_w + 2.8) / 1.0, 0.0, 1.0)
            * np.clip((af_w + 2.2) / 0.6, 0.0, 1.0)
        )

        n_a = 256
        des_a = rng.uniform(6.0, 26.0, size=n_a)
        ef_a = np.concatenate([
            rng.uniform(-15.0, -4.6, size=64),
            rng.uniform(12.5, 45.0, size=64),
            rng.uniform(-3.0, 8.0, size=64),
            rng.uniform(-0.3, 0.3, size=64),
        ])
        vr_a = np.concatenate([
            rng.uniform(-12.0, -2.9, size=64),
            rng.uniform(-1.0, 6.0, size=64),
            rng.uniform(-1.5, 1.5, size=64),
            rng.uniform(-0.1, 0.1, size=64),
        ])
        ae_a = rng.uniform(-4.5, 2.0, size=n_a)
        ae_a[192:] = rng.uniform(-0.1, 0.1, size=64)
        raw_a = np.zeros((n_a, 9), dtype=np.float32)
        raw_a[:, 0] = ae_a
        raw_a[:, 1] = ef_a
        raw_a[:, 2] = vr_a
        raw_a[:, 3] = rng.uniform(-4.0, 4.0, size=n_a)
        raw_a[:, 4] = rng.uniform(-1.5, 1.5, size=n_a)
        raw_a[:, 5] = np.clip(ef_a / des_a, -1.0, 2.0)
        raw_a[:64, 6] = rng.uniform(-5.5, -2.2, size=64)
        raw_a[:64, 7] = rng.uniform(-6.0, 1.0, size=64)
        raw_a[192:, 3] = rng.uniform(0.0, 5.0, size=64)
        raw_a[192:, 4] = 0.0
        raw_a[192:, 8] = rng.uniform(-1.5, 0.0, size=64)
        obs_a = raw_a / stds

        t_w = torch.tensor(obs_w, dtype=torch.float32, device=model.device)
        t_w0 = torch.tensor(obs_w_zero678, dtype=torch.float32, device=model.device)
        t_a = torch.tensor(obs_a, dtype=torch.float32, device=model.device)
        t_z = torch.zeros((1, 9), dtype=torch.float32, device=model.device)

        with torch.no_grad():
            base_w = orig_actor(t_w0) * 5.0
            delta = torch.tensor(
                (w_safe * (0.72 * af_w + 0.03 * dvd_w + 0.50 * rb_w)).astype(np.float32).reshape(-1, 1),
                dtype=torch.float32,
                device=model.device,
            )
            tgt_w = torch.clamp(base_w + delta, -5.0, 3.0) / 5.0
            tgt_a = orig_actor(t_a)

        pred_w = model.actor(t_w)
        pred_a = model.actor(t_a)
        pred_z = model.actor(t_z)
        loss = 3.0 * torch.mean((pred_w - tgt_w) ** 2) + 2.0 * torch.mean((pred_a - tgt_a) ** 2) + torch.mean(pred_z ** 2)
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()

    model.actor.eval()
    calibrate_zero_drift(model, obs_dim=obs_dim)
    if hasattr(model, "actor_target"):
        model.actor_target.load_state_dict(model.actor.state_dict())
    print("Pre-fine-tune Tier-3 phase-lead & bilateral consensus prior calibrated cleanly.", flush=True)
    return model


def expand_td3_policy_weights(base_model, target_model, base_obs_dim: int, target_obs_dim: int):
    """
    Transfers trained weights from a lower-dimensional (e.g. 6D) TD3 policy into an expanded
    (e.g. 9D) TD3 policy, initializing new observation input columns to zero so the expanded
    actor/critic starts identically at the base equilibrium policy.
    """
    base_sd = base_model.policy.state_dict()
    tgt_sd = target_model.policy.state_dict()
    actor_first = {"actor.mu.0.weight", "actor_target.mu.0.weight"}
    critic_first = {
        "critic.qf0.0.weight", "critic.qf1.0.weight",
        "critic_target.qf0.0.weight", "critic_target.qf1.0.weight",
    }
    with torch.no_grad():
        for k, v in base_sd.items():
            if k not in tgt_sd:
                continue
            if k in actor_first:
                w_new = torch.zeros_like(tgt_sd[k])
                w_new[:, :base_obs_dim] = v.to(w_new.device)
                tgt_sd[k] = w_new
            elif k in critic_first:
                w_new = torch.zeros_like(tgt_sd[k])
                w_new[:, :base_obs_dim] = v[:, :base_obs_dim].to(w_new.device)
                w_new[:, target_obs_dim:] = v[:, base_obs_dim:].to(w_new.device)
                tgt_sd[k] = w_new
            elif tgt_sd[k].shape == v.shape:
                tgt_sd[k] = v.to(tgt_sd[k].device).clone()
    target_model.policy.load_state_dict(tgt_sd)
    return target_model


def load_expanded_vecnormalize(vecnorm_pkl: str, raw_env, base_obs_dim: int, target_obs_dim: int):
    """Load VecNormalize reward/obs stats from base checkpoint and expand obs_rms to target_obs_dim."""
    base_raw_env = AccelTrafficEnv(num_cars=raw_env.num_cars, max_steps=raw_env.max_steps, obs_dim=base_obs_dim)
    base_vn = VecNormalize.load(vecnorm_pkl, base_raw_env)
    env = VecNormalize(raw_env, norm_obs=False, norm_reward=True, clip_reward=35.0)
    env.ret_rms = base_vn.ret_rms
    env.gamma = base_vn.gamma
    env.epsilon = base_vn.epsilon
    if hasattr(base_vn, "obs_rms") and base_vn.obs_rms is not None:
        env.obs_rms.mean[:base_obs_dim] = base_vn.obs_rms.mean[:base_obs_dim]
        env.obs_rms.var[:base_obs_dim] = base_vn.obs_rms.var[:base_obs_dim]
        env.obs_rms.count = base_vn.obs_rms.count
    return env


def train(fine_tune: str = "", timesteps: int = 350000, lr: float = 0.0002, gradient_steps: int = 2, run_id: str = "", seed: int = 42, update_active: bool = True, obs_dim: int = 6, target_noise: float = 0.15, preserve_base: bool = False, anchor_model: str = "", tier3_prior: bool = False):
    """
    Main decentralized Multi-Agent TD3 policy training loop.
    Optimizes direct continuous longitudinal acceleration commands.
    """
    import random
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    
    if not run_id:
        run_id = get_next_run_id()
    fine_tune_resolved = resolve_model_path(fine_tune) if fine_tune else ""
    base_obs_dim = obs_dim
    _probe = None
    if fine_tune_resolved and os.path.exists(fine_tune_resolved):
        _probe = load_td3(fine_tune_resolved, device="cpu")
        base_obs_dim = int(_probe.observation_space.shape[0])
        if obs_dim < base_obs_dim:
            obs_dim = base_obs_dim

    print(f"==================================================")
    print(f" Launching TD3 Multi-Agent Policy Training: {run_id} (Seed: {seed}, ObsDim: {obs_dim})")
    print(f" Target Steps: {timesteps} | LR: {lr} | Gradient Steps: {gradient_steps}")
    print(f"==================================================")

    # Instantiate decentralized VecEnv
    raw_env = AccelTrafficEnv(obs_dim=obs_dim, seed=seed)

    vecnorm_pkl = fine_tune_resolved.replace(".zip", "_vecnormalize.pkl") if fine_tune_resolved else ""

    if fine_tune_resolved and os.path.exists(vecnorm_pkl):
        print(f"Loading VecNormalize statistics from {vecnorm_pkl}")
        if obs_dim == base_obs_dim:
            env = VecNormalize.load(vecnorm_pkl, raw_env)
            env.training = True
            env.norm_obs = False
            env.norm_reward = True
            env.clip_reward = 35.0
        else:
            print(f"Expanding VecNormalize statistics from {base_obs_dim}D -> {obs_dim}D")
            env = load_expanded_vecnormalize(vecnorm_pkl, raw_env, base_obs_dim, obs_dim)
    else:
        env = VecNormalize(raw_env, norm_obs=False, norm_reward=True, clip_reward=35.0)

    env = VecMonitor(env)

    # Action noise: initial sigma with smooth linear decay to 0.02
    n_actions = env.action_space.shape[-1]
    noise_sigma = (0.06 if tier3_prior else (0.10 if preserve_base else 0.16)) if fine_tune_resolved else 0.25
    action_noise = OrnsteinUhlenbeckActionNoise(
        mean=np.zeros(n_actions),
        sigma=noise_sigma * np.ones(n_actions)
    )

    tb_log_dir = str(TENSORBOARD_DIR)
    lr_schedule = (lambda progress_remaining: lr * (0.18 + 0.82 * progress_remaining))

    orig_actor_anchor = None
    calm_actor_anchor = None
    if fine_tune_resolved and os.path.exists(fine_tune_resolved):
        import copy
        print(f"Fine-tuning from base model: {fine_tune_resolved} ({base_obs_dim}D -> {obs_dim}D)")
        if obs_dim == base_obs_dim:
            model = load_td3(
                fine_tune_resolved,
                env=env,
                learning_rate=lr_schedule,
                action_noise=action_noise,
                tensorboard_log=tb_log_dir
            )
            orig_actor_anchor = copy.deepcopy(model.actor).eval()
            model.gradient_steps = gradient_steps
            model.learning_starts = 7000 if preserve_base else 10000
            model.target_policy_noise = target_noise
            model.target_noise_clip = 0.30
        else:
            model = TD3(
                "MlpPolicy",
                env,
                verbose=1,
                learning_rate=lr_schedule,
                buffer_size=500000,
                learning_starts=7000 if preserve_base else 10000,
                batch_size=256,
                tau=0.005,
                gamma=0.99,
                train_freq=(1, "step"),
                gradient_steps=gradient_steps,
                action_noise=action_noise,
                target_policy_noise=target_noise,
                target_noise_clip=0.30,
                policy_kwargs=dict(net_arch=[400, 300]),
                tensorboard_log=tb_log_dir
            )
            expand_td3_policy_weights(_probe, model, base_obs_dim, obs_dim)
            orig_actor_anchor = copy.deepcopy(_probe.actor).eval()
            with torch.no_grad():
                z_base = torch.zeros((1, base_obs_dim), dtype=torch.float32, device=_probe.device)
                z_exp = torch.zeros((1, obs_dim), dtype=torch.float32, device=model.device)
                diff0 = abs(model.actor(z_exp).item() - _probe.actor(z_base).item())
                print(f"Warm-start {base_obs_dim}D -> {obs_dim}D policy equivalence at origin: |da(0)| = {diff0:.8f}")
        if anchor_model:
            anchor_resolved = resolve_model_path(anchor_model)
            if os.path.exists(anchor_resolved):
                _anc = load_td3(anchor_resolved, device="cpu")
                calm_actor_anchor = copy.deepcopy(_anc.actor).eval()
                print(f"Calm/safety anchor loaded from: {anchor_resolved}", flush=True)
        if hasattr(model, 'set_random_seed'):
            model.set_random_seed(seed)
        if tier3_prior and obs_dim == 9:
            calibrate_tier3_prior(model, obs_dim=obs_dim, seed=seed)
            orig_actor_anchor = copy.deepcopy(model.actor).eval()
        elif preserve_base or obs_dim != base_obs_dim:
            print("Preserving base policy directly (skipping wide-gap prior overwrite).", flush=True)
        else:
            calibrate_wide_gap_prior(model, obs_dim=obs_dim, seed=seed)
    else:
        print("Training fresh TD3 policy from scratch...")
        model = TD3(
            "MlpPolicy",
            env,
            verbose=1,
            learning_rate=lr_schedule,
            buffer_size=500000,
            learning_starts=3000,
            batch_size=256,
            tau=0.005,
            gamma=0.99,
            train_freq=(1, "step"),
            gradient_steps=gradient_steps,
            action_noise=action_noise,
            target_policy_noise=target_noise,
            target_noise_clip=0.35,
            policy_kwargs=dict(net_arch=[400, 300]),
            tensorboard_log=tb_log_dir,
            seed=seed
        )

    # Checkpoint setup (save every ~25,000 timesteps across multi-agent VecEnv)
    checkpoints_dir = MODELS_DIR / "checkpoints" / run_id
    checkpoints_dir.mkdir(parents=True, exist_ok=True)
    num_envs = getattr(raw_env, 'num_rl_cars', 14)
    ckpt_save_freq = max(1, 25000 // num_envs)
    checkpoint_callback = CheckpointCallback(
        save_freq=ckpt_save_freq,
        save_path=str(checkpoints_dir),
        name_prefix=run_id
    )
    progress_callback = TrainingProgressCallback(check_freq=500)
    noise_decay_callback = ActionNoiseDecayCallback(
        initial_sigma=noise_sigma,
        final_sigma=0.02,
        total_timesteps=int(timesteps * 0.85)
    )
    curriculum_callback = CurriculumProgressCallback(raw_env=raw_env, total_timesteps=timesteps)
    warmup_until = min(9000 if tier3_prior else (15000 if preserve_base else 25000), int(timesteps * 0.22)) if fine_tune_resolved else 0
    critic_warmup_callback = CriticWarmupCallback(warmup_until=warmup_until)
    cb_list = [checkpoint_callback, progress_callback, noise_decay_callback, curriculum_callback, critic_warmup_callback]
    if orig_actor_anchor is not None:
        cb_list.append(SafePriorAnchorCallback(orig_actor=orig_actor_anchor, warmup_until=warmup_until, lr=min(lr, 5e-5), obs_dim=obs_dim, seed=seed, preserve_base=preserve_base, calm_actor=calm_actor_anchor, tier3_prior=tier3_prior))
    callback = CallbackList(cb_list)

    print(f"Training policy across {timesteps} timesteps...")
    model.learn(
        total_timesteps=timesteps,
        log_interval=5,
        tb_log_name=run_id,
        callback=callback
    )
    print("Training finished.")

    # Analytical Zero-Drift Calibration
    obs_dim = env.observation_space.shape[0]
    calibrate_zero_drift(model, obs_dim=obs_dim)

    # Save versioned model to models/
    versioned_path = MODELS_DIR / run_id
    model.save(str(versioned_path))
    env.save(str(MODELS_DIR / f"{run_id}_vecnormalize.pkl"))
    print(f"Versioned model saved to: {versioned_path}.zip")

    # Update active model in models/ and PROJECT_ROOT if requested
    if update_active:
        model.save(str(MODELS_DIR / "td3_accel_agent"))
        env.save(str(MODELS_DIR / "td3_accel_agent_vecnormalize.pkl"))
        model.save(str(PROJECT_ROOT / "td3_accel_agent"))
        env.save(str(PROJECT_ROOT / "td3_accel_agent_vecnormalize.pkl"))
        print(f"Default active model updated in models/ and root as 'td3_accel_agent.zip'")

    # Quick evaluation
    print("\nRunning post-training quick rollout evaluation...")
    obs = env.reset()
    total_reward = 0.0
    for i in range(1000):
        actions, _ = model.predict(obs, deterministic=True)
        obs, rewards, dones, _ = env.step(actions)
        total_reward += float(np.sum(rewards))
        if any(dones):
            print(f"Rollout finished after {i + 1} steps.")
            break
    print(f"Total Post-Training Reward: {total_reward:.4f}")

def blend_model_soup(model_paths, weights, output_path):
    """
    Blends multiple trained TD3 policy checkpoints into a Polyak model soup.
    Performs analytical zero-drift calibration on the merged actor network.
    """
    assert len(model_paths) == len(weights), "Number of models must match number of weights"
    weights = np.array(weights, dtype=np.float32)
    weights = weights / np.sum(weights)

    print(f"Blending {len(model_paths)} checkpoints with weights {weights}...")
    base_model = load_td3(resolve_model_path(model_paths[0]))
    base_state_dict = base_model.actor.state_dict()

    blended_state_dict = {k: v.clone() * weights[0] for k, v in base_state_dict.items()}

    for i in range(1, len(model_paths)):
        m = load_td3(resolve_model_path(model_paths[i]))
        m_sd = m.actor.state_dict()
        for k in blended_state_dict:
            blended_state_dict[k] += m_sd[k] * weights[i]

    base_model.actor.load_state_dict(blended_state_dict)

    # Analytical zero-drift calibration on blended actor
    obs_dim = base_model.observation_space.shape[0]
    zeros_obs = torch.zeros((1, obs_dim), dtype=torch.float32, device=base_model.device)
    with torch.no_grad():
        x = zeros_obs
        for i in range(len(base_model.actor.mu) - 2):
            x = base_model.actor.mu[i](x)
        last_linear_idx = len(base_model.actor.mu) - 2
        pre_bias = torch.matmul(x, base_model.actor.mu[last_linear_idx].weight.t())
        base_model.actor.mu[last_linear_idx].bias.copy_(-pre_bias.squeeze())
        calib_act = base_model.actor(zeros_obs).item()
        print(f"Blended model zero-drift calibrated: a(0) = {calib_act:+.8f} m/s^2")

    out_p = Path(output_path)
    base_model.save(str(out_p))
    print(f"Polyak model soup saved to: {out_p}")
    return base_model

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train TD3 Multi-Agent Direct Acceleration Policy")
    parser.add_argument("--fine-tune", type=str, default="", help="Path to base model to fine-tune from")
    parser.add_argument("--timesteps", type=int, default=350000, help="Total training timesteps (default 350,000)")
    parser.add_argument("--lr", type=float, default=0.0002, help="Learning rate (default 0.0002)")
    parser.add_argument("--gradient-steps", type=int, default=2, help="Gradient steps per env step")
    parser.add_argument("--run-id", type=str, default="", help="Custom run ID (e.g. TD3_59)")
    parser.add_argument("--seed", type=int, default=42, help="Random seed (default 42)")
    parser.add_argument("--obs-dim", type=int, default=6, help="Observation dimension (6, 7, or 9; default 6 canonical)")
    parser.add_argument("--target-noise", type=float, default=0.15, help="TD3 target policy smoothing noise")
    parser.add_argument("--no-update-active", action="store_true", help="Do not overwrite default active model in models/ and root")
    parser.add_argument("--preserve-base", action="store_true", help="Preserve base model without wide-gap prior overwrite and anchor safe manifolds to it")
    parser.add_argument("--anchor-model", type=str, default="", help="Optional separate calm/safety anchor model path for SafePriorAnchorCallback")
    parser.add_argument("--tier3-prior", action="store_true", help="Calibrate 9D Tier-3 phase-lead & bilateral consensus prior before RL fine-tuning")
    parser.add_argument("--soup-models", nargs="+", default=[], help="List of model checkpoint paths to blend")
    parser.add_argument("--soup-weights", nargs="+", type=float, default=[], help="Weights for Polyak soup blending")
    parser.add_argument("--soup-output", type=str, default="models/TD3_58.zip", help="Output path for blended model")
    args, _ = parser.parse_known_args()

    if args.soup_models:
        weights = args.soup_weights if args.soup_weights else [1.0 / len(args.soup_models)] * len(args.soup_models)
        blend_model_soup(args.soup_models, weights, args.soup_output)
    else:
        train(
            fine_tune=args.fine_tune,
            timesteps=args.timesteps,
            lr=args.lr,
            gradient_steps=args.gradient_steps,
            run_id=args.run_id,
            seed=args.seed,
            update_active=not args.no_update_active,
            obs_dim=args.obs_dim,
            target_noise=args.target_noise,
            preserve_base=args.preserve_base,
            anchor_model=args.anchor_model,
            tier3_prior=args.tier3_prior,
        )
