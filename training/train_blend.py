"""
Train the learned-iF TD3 policy (env/blend_env.py) from scratch for one seed.

    python training/train_blend.py --seed 0 --timesteps 300000 --out results/blend_v1

Every hyperparameter is fixed here; seeds are the only thing that changes between runs.
"""
import argparse
import os
import pickle
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import torch  # noqa: E402
from stable_baselines3 import TD3  # noqa: E402
from stable_baselines3.common.noise import NormalActionNoise  # noqa: E402
from stable_baselines3.common.callbacks import BaseCallback  # noqa: E402

from env.blend_env import BlendTrafficEnv, REWARD_WEIGHTS, N_AGENTS  # noqa: E402

HPARAMS = dict(learning_rate=3e-4, buffer_size=300_000, learning_starts=5_000, batch_size=256,
               tau=0.005, gamma=0.98, train_freq=1, gradient_steps=4, policy_delay=2,
               target_policy_noise=0.2, target_noise_clip=0.5, net_arch=[256, 256], action_noise_sigma=0.3)


class Logger(BaseCallback):
    def __init__(self, path):
        super().__init__()
        self.path, self.acc, self.n, self.t0 = path, None, 0, time.time()

    def _on_step(self):
        env = self.training_env
        b = env.last_breakdown
        if self.acc is None:
            self.acc = {k: 0.0 for k in b}
        for k, v in b.items():
            self.acc[k] += v / N_AGENTS
        self.n += 1
        if self.n % 2000 == 0:
            row = {'timesteps': self.num_timesteps, 'elapsed_s': round(time.time() - self.t0),
                   'lam': round(getattr(env, 'lam', 0.0), 3),
                   **{k: round(v / 2000, 4) for k, v in self.acc.items()}}
            with open(self.path, 'a') as f:
                f.write(json.dumps(row) + '\n')
            self.acc = {k: 0.0 for k in b}
        return True


class Checkpoint(BaseCallback):
    """Save model, replay buffer and env stream state every `every` env steps (atomic renames)."""
    def __init__(self, ck_model, ck_buf, ck_env, env, every=int(os.environ.get('CKPT_EVERY', 5000))):
        super().__init__()
        self.ck_model, self.ck_buf, self.ck_env, self.env, self.every, self.n = ck_model, ck_buf, ck_env, env, every, 0

    def _on_step(self):
        self.n += 1
        if self.n % self.every == 0:
            tmp = self.ck_model.with_suffix('.tmp.zip')
            self.model.save(tmp)
            self.model.save_replay_buffer(self.ck_buf.with_suffix('.tmp'))
            self.ck_env.with_suffix('.tmp').write_bytes(pickle.dumps(
                {'rng': self.env.rng.bit_generator.state, 'episode': self.env.episode, 'lam': self.env.lam}))
            os.replace(tmp, self.ck_model)
            os.replace(self.ck_buf.with_suffix('.tmp'), self.ck_buf)
            os.replace(self.ck_env.with_suffix('.tmp'), self.ck_env)
        return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--timesteps', type=int, default=300_000)
    ap.add_argument('--out', default='results/blend_v1')
    ap.add_argument('--mode', default='learned', choices=['learned', 'residual', 'residual3', 'mpc_if', 'mpc_res', 'accel', 'mpc_if2', 'mpc_res2', 'mpc_res3'])
    ap.add_argument('--energy-weight', type=float, default=None, help='override REWARD_WEIGHTS[energy]')
    a = ap.parse_args()
    torch.set_num_threads(1)
    out = ROOT / a.out
    (out / 'models').mkdir(parents=True, exist_ok=True)
    (out / 'logs').mkdir(parents=True, exist_ok=True)
    run = f'{out.name}_s{a.seed}'
    if a.energy_weight is not None:
        REWARD_WEIGHTS['energy'] = a.energy_weight
    env = BlendTrafficEnv(seed=a.seed, mode=a.mode)
    h = HPARAMS
    log = out / 'logs' / f'{run}.jsonl'
    ck = out / 'ckpt'
    ck.mkdir(exist_ok=True)
    ck_model, ck_buf, ck_env = ck / f'{run}.zip', ck / f'{run}_buffer.pkl', ck / f'{run}_env.pkl'
    t0 = time.time()
    if ck_model.exists() and ck_buf.exists() and ck_env.exists():
        # resume after an interruption: weights, optimiser, replay buffer, scenario stream, lambda
        model = TD3.load(ck_model, env=env, device='cpu')
        model.load_replay_buffer(ck_buf)
        st = pickle.loads(ck_env.read_bytes())
        env.rng.bit_generator.state, env.episode, env.lam = st['rng'], st['episode'], st['lam']
        done = model.num_timesteps
        print('resumed', run, 'at', done, flush=True)
        model.learn(total_timesteps=a.timesteps - done, callback=[Logger(log), Checkpoint(ck_model, ck_buf, ck_env, env)],
                    reset_num_timesteps=False)
        finish(model, out, run, a, h, t0)
        return
    model = TD3('MlpPolicy', env, learning_rate=h['learning_rate'], buffer_size=h['buffer_size'],
                learning_starts=h['learning_starts'], batch_size=h['batch_size'], tau=h['tau'], gamma=h['gamma'],
                train_freq=h['train_freq'], gradient_steps=h['gradient_steps'], policy_delay=h['policy_delay'],
                target_policy_noise=h['target_policy_noise'], target_noise_clip=h['target_noise_clip'],
                action_noise=NormalActionNoise(np.zeros(1), h['action_noise_sigma'] * np.ones(1)),
                policy_kwargs=dict(net_arch=h['net_arch']), seed=a.seed, device='cpu', verbose=0)
    log.write_text('')
    model.learn(total_timesteps=a.timesteps, callback=[Logger(log), Checkpoint(ck_model, ck_buf, ck_env, env)])
    finish(model, out, run, a, h, t0)


def finish(model, out, run, a, h, t0):
    model.save(out / 'models' / f'{run}.zip')
    (out / 'logs' / f'{run}.meta.json').write_text(json.dumps(
        {'seed': a.seed, 'timesteps': a.timesteps, 'mode': a.mode, 'hparams': h, 'reward_weights': REWARD_WEIGHTS,
         'train_minutes': round((time.time() - t0) / 60, 1)}, indent=1))
    print('saved', run, round((time.time() - t0) / 60, 1), 'min')


if __name__ == '__main__':
    main()
