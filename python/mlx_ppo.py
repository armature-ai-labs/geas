"""PPO in MLX (Apple GPU through Metal), a line-by-line port of rsl_rl 5.0.1's PPO with the
replica's settings, on the armature-sim Rust env. No PyTorch.

  .venv-mlx/bin/python python/mlx_ppo.py --task velocity --motor hd1910 --envs 4096 --iters 3000

Matches rsl_rl (python/train.py) so the two learners can be compared like for like:
  * actor and critic: MLP 512-256-128 ELU, each with its own empirical observation normaliser
    (updated with every new observation during rollouts, eps 1e-2);
  * Gaussian policy with a state-independent std parameter (init 1.0, "scalar");
  * 24 steps per env, GAE (gamma 0.99, lambda 0.95), time-out bootstrapping, advantages
    normalised over the whole batch;
  * 5 epochs x 4 minibatches (one permutation per update), clipped surrogate (0.2), clipped value
    loss, value coef 1.0, entropy coef 0.01, grad-norm clip 1.0 per network, Adam lr 1e-3 with
    the adaptive KL schedule (desired KL 0.01);
  * episodes start at random lengths.
Prints rsl_rl-style lines (the Training Studio reads them) and saves model_N.npz checkpoints;
python/mlx_to_torch.py converts one into an rsl_rl .pt for evaluation, replay and ONNX export.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import numpy as np
from mlx.utils import tree_flatten, tree_map, tree_unflatten

sys.path.insert(0, str(Path(__file__).resolve().parent))
from armature_np import ROOT, ArmatureNumpyEnv  # noqa: E402

RB = ROOT / "third_party/microduck-replica/software/training/src/mjlab_microduck/robot"
PARAMS = {"hd1910": RB / "hd1910/1910_m6.json", "xl330": ROOT / "params/xl330_m6.json"}
SCENES = {"velocity": RB / "microduck/scene_walk.xml", "velocity-real": RB / "microduck/scene_walk.xml", "standup": RB / "microduck/scene.xml",
          "standup-roll": RB / "microduck/scene.xml", "standup-roll2": RB / "microduck/scene.xml", "standup-smooth": RB / "microduck/scene.xml"}

HIDDEN = (512, 256, 128)


class Dist:
    """Training across several Macs (or processes) with MLX's ring backend; started by mlx.launch.

    One process per Mac, each with its own robots on its own GPU. Every Mac starts from the same
    weights (same init seed) and keeps them identical:
      exact: gradients are averaged after every minibatch (as one big batch on one machine);
             about 1.8 MB per sync, 20 syncs per iteration: for a cable or 10 Gb Ethernet;
      light: each Mac does its own update, then weights and Adam state are averaged once per
             iteration: one sync per iteration, fine over Wi-Fi, slightly less exact.
    Observation normalisers and advantage scaling use statistics over all Macs.
    Without mlx.launch (one process) every call is a no-op."""

    def __init__(self, sync: str = "exact"):
        self.group = mx.distributed.init() if mx.distributed.is_available() else None
        self.size = self.group.size() if self.group is not None else 1
        self.rank = self.group.rank() if self.group is not None else 0
        self.sync = sync
        self.on = self.size > 1

    def sum(self, x: mx.array) -> mx.array:
        if not self.on:
            return x
        return mx.distributed.all_sum(x, group=self.group, stream=mx.cpu)

    def mean(self, x: mx.array) -> mx.array:
        return self.sum(x) / self.size if self.on else x

    def mean_tree(self, tree):
        """Average every array of a parameter tree in one all-reduce (one message, not one per array)."""
        if not self.on:
            return tree
        flat = tree_flatten(tree)
        shapes = [v.shape for _, v in flat]
        vec = mx.concatenate([v.reshape(-1).astype(mx.float32) for _, v in flat])
        vec = self.mean(vec)
        mx.eval(vec)
        out, i = [], 0
        for (k, v), shp in zip(flat, shapes):
            n = v.size
            if len(shp) == 0:  # scalars (Adam's step, the learning rate): plain values, no 0-d GPU copy
                out.append((k, mx.array(vec[i].item(), dtype=v.dtype)))
            else:
                out.append((k, vec[i:i + n].reshape(shp).astype(v.dtype)))
            i += n
        return tree_unflatten(out)


DIST = Dist()  # replaced in main() with the chosen sync mode


class Normalizer:
    """rsl_rl EmpiricalNormalization: running mean / population variance, (x - mean) / (std + eps)."""

    def __init__(self, dim: int, eps: float = 1e-2):
        self.mean = mx.zeros((1, dim))
        self.var = mx.ones((1, dim))
        self.std = mx.ones((1, dim))
        self.count = 0
        self.eps = eps

    def update(self, x: mx.array):
        n = x.shape[0]
        if DIST.on:  # statistics over every Mac's robots, so all normalisers stay identical
            s = DIST.sum(mx.concatenate([mx.sum(x, axis=0, keepdims=True), mx.sum(x * x, axis=0, keepdims=True)]))
            n = n * DIST.size
            mean_x = s[0:1] / n
            var_x = mx.maximum(s[1:2] / n - mean_x * mean_x, 0.0)
        else:
            mean_x = mx.mean(x, axis=0, keepdims=True)
            var_x = mx.var(x, axis=0, keepdims=True)
        self.count += n
        rate = n / self.count
        delta = mean_x - self.mean
        self.mean = self.mean + rate * delta
        self.var = mx.maximum(self.var + rate * (var_x - self.var + delta * (mean_x - self.mean)), 0.0)
        self.std = mx.sqrt(self.var)

    def state(self):
        return {"mean": self.mean, "var": self.var, "std": self.std, "count": mx.array(self.count)}


def elu(x):
    """ELU with a finite gradient everywhere. mlx.nn.elu is where(x > 0, x, exp(x) - 1); for x above
    ~88 the unused exp(x) branch overflows and its gradient (inf * 0) is NaN, which killed the first
    MLX benchmark at iteration 141 once critic pre-activations grew that large. Same values."""
    return mx.where(x > 0, x, mx.exp(mx.minimum(x, 0.0)) - 1.0)


class MLP(nn.Module):
    def __init__(self, in_dim: int, out_dim: int):
        super().__init__()
        dims = (in_dim, *HIDDEN, out_dim)
        self.layers = [nn.Linear(a, b) for a, b in zip(dims[:-1], dims[1:])]

    def __call__(self, x):
        for layer in self.layers[:-1]:
            x = elu(layer(x))
        return self.layers[-1](x)


class Actor(nn.Module):
    def __init__(self, obs_dim: int, act_dim: int, init_std: float = 1.0):
        super().__init__()
        self.mlp = MLP(obs_dim, act_dim)
        self.std_param = mx.full((act_dim,), init_std)

    def __call__(self, x):
        return self.mlp(x)


LOG_SQRT_2PI = 0.5 * math.log(2 * math.pi)


def log_prob(mean, std, a):
    return mx.sum(-((a - mean) ** 2) / (2 * std**2) - mx.log(std) - LOG_SQRT_2PI, axis=-1)


def entropy(std, batch):
    return mx.broadcast_to(mx.sum(0.5 + LOG_SQRT_2PI + mx.log(std)), (batch,))


def kl(old_mean, old_std, mean, std):
    return mx.sum(mx.log(std / old_std) + (old_std**2 + (old_mean - mean) ** 2) / (2 * std**2) - 0.5, axis=-1)


def clip_by_norm(grads, max_norm):
    clipped, _ = optim.clip_grad_norm(grads, max_norm)
    return clipped


class PPO:
    def __init__(self, obs_dim, critic_dim, act_dim, *, lr=1e-3, gamma=0.99, lam=0.95, clip=0.2, epochs=5,
                 minibatches=4, value_coef=1.0, entropy_coef=0.01, desired_kl=0.01, max_grad_norm=1.0):
        self.actor = Actor(obs_dim, act_dim)
        self.critic = MLP(critic_dim, 1)
        self.actor_norm = Normalizer(obs_dim)
        self.critic_norm = Normalizer(critic_dim)
        mx.eval(self.actor.parameters(), self.critic.parameters())
        self.lr = lr
        self.gamma, self.lam, self.clip, self.epochs, self.minibatches = gamma, lam, clip, epochs, minibatches
        self.value_coef, self.entropy_coef, self.desired_kl, self.max_grad_norm = value_coef, entropy_coef, desired_kl, max_grad_norm
        self._both = _Both(self.actor, self.critic)
        self.opt = optim.Adam(learning_rate=lr)
        self.opt.init(self._both.trainable_parameters())
        self._grad_fn = nn.value_and_grad(self._both, self._loss)
        self._build()

    def _build(self):
        self._state = [self._both.state, self.opt.state]
        # Collectives run on the CPU stream; keep the distributed step uncompiled.
        compile_ = os.environ.get("ARMATURE_MLX_COMPILE", "1") == "1" and not DIST.on
        self._step = mx.compile(self._step_impl, inputs=self._state, outputs=self._state) if compile_ else self._step_impl
        self._act = mx.compile(self._act_impl, inputs=self._state) if compile_ else self._act_impl

    # ---- rollout -------------------------------------------------------------------------
    def _norm_state(self):
        a, c = self.actor_norm, self.critic_norm
        return a.mean, a.std + a.eps, c.mean, c.std + c.eps

    def act(self, obs: mx.array, critic_obs: mx.array):
        noise = mx.random.normal((obs.shape[0], self.actor.std_param.shape[0]))
        return self._act(obs, critic_obs, noise, *self._norm_state())

    def _act_impl(self, obs, critic_obs, noise, am, asd, cm, csd):
        mean = self.actor((obs - am) / asd)
        std = mx.broadcast_to(self.actor.std_param, mean.shape)
        actions = mean + std * noise
        values = self.critic((critic_obs - cm) / csd)[:, 0]
        return actions, values, log_prob(mean, std, actions), mean, std

    def value(self, critic_obs):
        _, _, cm, csd = self._norm_state()
        return self.critic((critic_obs - cm) / csd)[:, 0]

    # ---- update ----------------------------------------------------------------------------
    def _loss(self, both, obs, critic_obs, actions, old_logp, old_values, advantages, returns, am, asd, cm, csd):
        mean = both.actor((obs - am) / asd)
        std = mx.broadcast_to(both.actor.std_param, mean.shape)
        logp = log_prob(mean, std, actions)
        values = both.critic((critic_obs - cm) / csd)[:, 0]
        ratio = mx.exp(logp - old_logp)
        surrogate = mx.maximum(-advantages * ratio, -advantages * mx.clip(ratio, 1 - self.clip, 1 + self.clip)).mean()
        value_clipped = old_values + mx.clip(values - old_values, -self.clip, self.clip)
        value_loss = mx.maximum((values - returns) ** 2, (value_clipped - returns) ** 2).mean()
        ent = entropy(both.actor.std_param, obs.shape[0]).mean()
        loss = surrogate + self.value_coef * value_loss - self.entropy_coef * ent
        return loss, (surrogate, value_loss, ent, mean, std)

    def _step_impl(self, obs, cobs, acts, old_logp, old_v, adv, ret, old_mean, old_std, am, asd, cm, csd):
        """One minibatch: KL-adaptive lr (set before the step, as rsl_rl does), clipped grads, Adam."""
        (_, (surr, vloss, ent, mean, std)), grads = self._grad_fn(
            self._both, obs, cobs, acts, old_logp, old_v, adv, ret, am, asd, cm, csd)
        k = kl(old_mean, old_std, mean, std).mean()
        if DIST.on and DIST.sync == "exact":
            # One all-reduce: gradients plus [kl, finite flag], so every Mac takes the same step.
            fin = (mx.isfinite(surr) & mx.isfinite(vloss)).astype(mx.float32)
            both = DIST.mean_tree({"g": grads, "s": mx.stack([k, fin])})
            grads, k = both["g"], both["s"][0]
            all_finite = both["s"][1] > 0.999
        lr = self.opt.learning_rate
        lr = mx.where(k > self.desired_kl * 2.0, mx.maximum(1e-5, lr / 1.5),
                      mx.where((k < self.desired_kl / 2.0) & (k > 0.0), mx.minimum(1e-2, lr * 1.5), lr))
        self.opt.learning_rate = lr
        ga, na = optim.clip_grad_norm(grads["actor"], self.max_grad_norm)
        gc, nc = optim.clip_grad_norm(grads["critic"], self.max_grad_norm)
        ok = mx.isfinite(na) & mx.isfinite(nc) & mx.isfinite(surr) & mx.isfinite(vloss)
        if DIST.on and DIST.sync == "exact":
            ok = mx.isfinite(na) & mx.isfinite(nc) & all_finite  # the same decision on every Mac
        # A non-finite minibatch (inf/NaN loss or gradient) is skipped: parameters and Adam state are
        # kept as they were. rsl_rl has no such guard; it only triggers on a numerical blow-up.
        old_params = self._both.parameters()
        old_state = tree_map(lambda x: x, self.opt.state)  # new dicts, same arrays: survives the in-place update
        self.opt.update(self._both, {"actor": ga, "critic": gc})
        keep = lambda new, old: mx.where(ok, new, old)  # noqa: E731
        self._both.update(tree_map(keep, self._both.parameters(), old_params))
        merged = tree_map(keep, self.opt.state, old_state)
        for key in list(self.opt.state.keys()):  # in place: the compiled step captured this dict
            self.opt.state[key] = merged[key]
        return mx.stack([mx.where(ok, surr, 0.0), mx.where(ok, vloss, 0.0), ent, k, na, nc, 1.0 - ok.astype(mx.float32)])

    def update(self, b: dict) -> dict:
        T, N = b["rewards"].shape
        # GAE with time-out bootstrapping already folded into rewards by the caller.
        advantages = np.zeros((T, N), np.float32)
        adv = np.zeros(N, np.float32)
        values = b["values"]
        for t in reversed(range(T)):
            next_values = b["last_values"] if t == T - 1 else values[t + 1]
            not_done = 1.0 - b["dones"][t]
            delta = b["rewards"][t] + not_done * self.gamma * next_values - values[t]
            adv = delta + not_done * self.gamma * self.lam * adv
            advantages[t] = adv
        returns = advantages + values
        raw_adv_max = float(np.abs(advantages).max())
        if DIST.on:
            st = DIST.sum(mx.array([float(advantages.sum()), float((advantages.astype(np.float64) ** 2).sum()),
                                    float(advantages.size)], dtype=mx.float32))
            tot, sq, cnt = (float(v) for v in st.tolist())
            m = tot / cnt
            sd = math.sqrt(max(sq - cnt * m * m, 0.0) / max(cnt - 1, 1))
            advantages = (advantages - m) / (sd + 1e-8)
        else:
            advantages = (advantages - advantages.mean()) / (advantages.std(ddof=1) + 1e-8)

        flat = lambda x: mx.array(x.reshape(T * N, *x.shape[2:]))  # noqa: E731
        data = [flat(b["obs"]), flat(b["critic"]), flat(b["actions"]), flat(b["logp"]), flat(values),
                flat(advantages), flat(returns), flat(b["mean"]), flat(b["std"])]
        norm = self._norm_state()
        size = (T * N) // self.minibatches
        perm = mx.array(np.random.permutation(size * self.minibatches))
        stats = []
        for _ in range(self.epochs):
            for i in range(self.minibatches):
                idx = perm[i * size:(i + 1) * size]
                stats.append(self._step(*[d[idx] for d in data], *norm))
                mx.eval(stats[-1], self._state)  # keep the graph per minibatch small
        if DIST.on and DIST.sync == "light":
            # One sync per iteration: average weights and Adam state, and the learning rate.
            self._both.update(DIST.mean_tree(self._both.parameters()))
            avg = DIST.mean_tree(self.opt.state)
            for key in list(self.opt.state.keys()):
                self.opt.state[key] = avg[key]
            mx.eval(self._both.parameters(), self.opt.state)
        st = mx.stack(stats)
        s = mx.mean(st, axis=0).tolist()
        mx_ = mx.max(st, axis=0).tolist()
        skipped = int(mx.sum(st[:, 6]).item())
        good = max(1, len(stats) - skipped)
        self.lr = float(self.opt.learning_rate.item())
        return {"surrogate": s[0] * len(stats) / good, "value": s[1] * len(stats) / good, "entropy": s[2], "kl": s[3],
                "grad_actor_max": mx_[4], "grad_critic_max": mx_[5], "skipped": skipped,
                "returns_absmax": float(np.abs(returns).max()), "adv_raw_absmax": raw_adv_max}

    def save(self, path: Path, iteration: int):
        flat = {k: v for k, v in tree_flatten(self._both.parameters())}
        for prefix, norm in (("actor_norm", self.actor_norm), ("critic_norm", self.critic_norm)):
            for name, value in norm.state().items():
                flat[f"{prefix}.{name}"] = value
        for k, v in tree_flatten(self.opt.state):
            flat[f"opt.{k}"] = v
        flat["meta.iteration"] = mx.array(iteration)
        flat["meta.lr"] = mx.array(self.lr)
        tmp = path.with_name(path.stem + ".tmp.npz")
        mx.savez(str(tmp), **flat)
        os.replace(tmp, path)

    def load(self, path: Path) -> int:
        w = dict(mx.load(str(path)))
        params = [(k, v) for k, v in w.items() if k.startswith(("actor.", "critic."))]
        self._both.update(tree_unflatten(params))
        for prefix, norm in (("actor_norm", self.actor_norm), ("critic_norm", self.critic_norm)):
            norm.mean, norm.var, norm.std = w[f"{prefix}.mean"], w[f"{prefix}.var"], w[f"{prefix}.std"]
            norm.count = int(w[f"{prefix}.count"].item())
        opt = [(k[4:], v) for k, v in w.items() if k.startswith("opt.")]
        if opt:
            self.opt.state = tree_unflatten(opt)
        self.lr = float(w["meta.lr"].item()) if "meta.lr" in w else self.lr
        self.opt.learning_rate = mx.array(self.lr)
        mx.eval(self._both.parameters(), self.opt.state)
        self._build()
        return int(w["meta.iteration"].item()) if "meta.iteration" in w else 0


def torch_python() -> Path | None:
    p = os.environ.get("ARMATURE_TORCH_PYTHON") or str(ROOT / "third_party/microduck-replica/software/training/.venv/bin/python")
    return Path(p) if Path(p).is_file() else None


def write_torch_checkpoint(npz: Path, task: str, motor: str):
    """model_N.npz -> model_N.pt (rsl_rl layout) through the PyTorch env, written atomically."""
    py = torch_python()
    if py is None:
        print("[armature-mlx] no PyTorch env found for .pt copies (set ARMATURE_TORCH_PYTHON)", flush=True)
        return
    tmp = npz.with_name(npz.stem + ".pt.tmp")
    r = subprocess.run([str(py), str(Path(__file__).with_name("mlx_to_torch.py")), str(npz), "--task", task,
                        "--motor", motor, "--out", str(tmp)], capture_output=True, text=True)
    if r.returncode == 0:
        os.replace(tmp, npz.with_suffix(".pt"))
    else:
        print(f"[armature-mlx] .pt conversion failed for {npz.name}: {r.stderr.strip()[-400:]}", flush=True)


class _Both(nn.Module):
    def __init__(self, actor, critic):
        super().__init__()
        self.actor, self.critic = actor, critic


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", default="velocity", choices=["velocity", "velocity-real", "standup", "standup-roll", "standup-roll2", "standup-smooth"])
    ap.add_argument("--motor", default="hd1910", choices=["hd1910", "xl330"])
    ap.add_argument("--envs", type=int, default=4096)
    ap.add_argument("--iters", type=int, default=1000)
    ap.add_argument("--steps", type=int, default=24, help="steps per env per iteration")
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--save-interval", type=int, default=250)
    ap.add_argument("--log-dir", default=None)
    ap.add_argument("--device", default="gpu", choices=["gpu", "cpu"])
    ap.add_argument("--physics", default="cpu", choices=["cpu", "gpu"],
                    help="cpu: MuJoCo C per env; gpu: Geas GPU physics (Apple GPU, macOS)")
    ap.add_argument("--resume", default=None, help="model_N.npz (or the model_N.pt written next to it)")
    ap.add_argument("--sync", default="exact", choices=["exact", "light"],
                    help="across Macs (mlx.launch): exact = average gradients every minibatch (cable / 10 GbE); "
                         "light = average weights once per iteration (Wi-Fi)")
    ap.add_argument("--curriculum-envs", type=int, default=4096,
                    help="the curriculum advances by robot-steps / this (4,096 = the reference setting); "
                         "0 = by steps per robot, the behaviour before 0.1.3")
    ap.add_argument("--minibatches", type=int, default=0,
                    help="minibatches per epoch (default: 4 per 4,096 robots, so the minibatch size stays fixed)")
    ap.add_argument("--torch-checkpoints", action="store_true",
                    help="also write model_N.pt (rsl_rl layout) next to each model_N.npz, for the Studio and eval tools")
    a = ap.parse_args()

    mx.set_default_device(mx.gpu if a.device == "gpu" else mx.cpu)
    global DIST
    DIST = Dist(a.sync)
    lead = DIST.rank == 0
    mx.random.seed(a.seed)  # same seed on every Mac: identical initial weights
    np.random.seed(a.seed + 1000 * DIST.rank)
    log_dir = Path(a.log_dir or ROOT / "runs" / f"{datetime.now():%Y-%m-%d_%H-%M-%S}_mlx_{a.task}_{a.motor}_{a.envs}")
    log_dir.mkdir(parents=True, exist_ok=True)
    env = ArmatureNumpyEnv(str(SCENES[a.task]), str(PARAMS[a.motor]), a.envs, motor=a.motor, task=a.task,
                           num_threads=a.threads, seed=a.seed + 1000 * DIST.rank)  # different robots per Mac
    if a.physics == "gpu":
        env.enable_gpu()
    total_envs = a.envs * DIST.size
    minibatches = a.minibatches or max(4, round(4 * total_envs / 4096))
    ppo = PPO(env.obs_dim, env.critic_dim, env.num_actions, lr=a.lr, minibatches=minibatches)

    def curriculum_tick(it):
        # Same curriculum per sample at any batch size: with 16,384 robots a stage comes after
        # a quarter of the iterations it takes with 4,096.
        if a.curriculum_envs <= 0:
            return it * a.steps
        return int(it * a.steps * total_envs / a.curriculum_envs)
    mx.random.seed(a.seed + 1000 * DIST.rank)  # different action noise per Mac
    if DIST.on:
        # Every Mac must hold the same weights; a mismatch here means different code or versions.
        flat = mx.concatenate([v.reshape(-1) for _, v in tree_flatten(ppo._both.parameters())])
        chk = mx.sum(flat * mx.arange(flat.size, dtype=mx.float32) / flat.size)
        spread = float(mx.abs(DIST.mean(chk[None])[0] - chk).item())
        if spread > 1e-4:
            raise SystemExit(f"[armature-mlx] rank {DIST.rank}: initial weights differ across Macs ({spread:.3g})")
    start = 0
    if a.resume:
        src = Path(a.resume)
        src = src.with_suffix(".npz") if src.suffix == ".pt" else src
        start = ppo.load(src)
        # Keep the curriculum where the checkpoint left it, not back at stage 0.
        env.set_common_step(curriculum_tick(start))
        print(f"[armature-mlx] resumed from {src} at iteration {start} (curriculum tick {curriculum_tick(start)})", flush=True)
    end_it = start + a.iters

    def save(it):
        if not lead:
            return
        path = log_dir / f"model_{it}.npz"
        ppo.save(path, it)
        if a.torch_checkpoints:
            write_torch_checkpoint(path, a.task, a.motor)
    if lead:
        (log_dir / "train_cfg.json").write_text(json.dumps(
            {"args": vars(a), "learner": "mlx", "mlx": mx.__version__, "ranks": DIST.size,
             "sync": a.sync if DIST.on else None, "device": str(mx.default_device()), "obs_dim": env.obs_dim,
             "critic_dim": env.critic_dim, "minibatches": minibatches, "curriculum_ticks_per_iteration": curriculum_tick(1)}, indent=1))
    print(f"[armature-mlx] task={a.task} motor={a.motor} envs={a.envs} device={mx.default_device()} "
          f"obs={env.obs_dim} critic={env.critic_dim}"
          + (f" rank {DIST.rank}/{DIST.size} sync={a.sync} (robots in total {a.envs * DIST.size})" if DIST.on else ""),
          flush=True)
    print(f"Logging experiment in directory: {log_dir.resolve()}", flush=True)

    env.reset()
    env.set_episode_ticks(np.random.randint(0, env.max_episode_length, size=env.num_envs))  # init_at_random_ep_len
    T, N = a.steps, env.num_envs
    buf = {k: np.zeros((T, N) + s, np.float32) for k, s in
           (("obs", (env.obs_dim,)), ("critic", (env.critic_dim,)), ("actions", (env.num_actions,)),
            ("mean", (env.num_actions,)), ("std", (env.num_actions,)), ("logp", ()), ("values", ()),
            ("rewards", ()), ("dones", ()))}
    ep_ret = np.zeros(N, np.float64)
    ep_len = np.zeros(N, np.int64)
    from collections import deque

    finished_ret, finished_len = deque(maxlen=100), deque(maxlen=100)
    t_start = time.time()
    for it in range(start, end_it):
        t0 = time.time()
        if a.curriculum_envs > 0 and total_envs != a.curriculum_envs:
            env.set_common_step(curriculum_tick(it))
        nonfinite = {"obs": 0, "critic": 0, "rew": 0}
        rew_absmax = 0.0
        for t in range(T):
            obs = mx.array(env.obs)
            cobs = mx.array(env.critic)
            actions, values, logp, mean, std = ppo.act(obs, cobs)
            mx.eval(actions, values, logp, mean, std)
            buf["obs"][t] = env.obs
            buf["critic"][t] = env.critic
            act_np = np.array(actions, copy=False)
            buf["actions"][t] = act_np
            buf["values"][t] = np.array(values, copy=False)
            buf["logp"][t] = np.array(logp, copy=False)
            buf["mean"][t] = np.array(mean, copy=False)
            buf["std"][t] = np.array(std, copy=False)
            env.step(act_np)
            for name, arr in (("obs", env.obs), ("critic", env.critic), ("rew", env.rew)):
                bad = ~np.isfinite(arr)
                if bad.any():
                    nonfinite[name] += int(bad.sum())
                    arr[bad] = 0.0  # Rust-owned buffer; the env resets those robots (NaN state = fell)
            rew = env.rew.astype(np.float32)
            rew_absmax = max(rew_absmax, float(np.abs(rew).max()))
            done = env.done.astype(np.float32)
            timeout = env.timeout.astype(np.float32)
            buf["rewards"][t] = rew + ppo.gamma * buf["values"][t] * timeout
            buf["dones"][t] = done
            ppo.actor_norm.update(mx.array(env.obs))
            ppo.critic_norm.update(mx.array(env.critic))
            ep_ret += rew
            ep_len += 1
            ended = done > 0
            if ended.any():
                finished_ret.extend(ep_ret[ended].tolist())
                finished_len.extend(ep_len[ended].tolist())
                ep_ret[ended] = 0
                ep_len[ended] = 0
        terms = env.take_term_means()  # per-term reward means over this iteration, as train.py logs them
        ep_count, ep_mean_ret = env.take_episode_stats()
        buf["last_values"] = np.array(ppo.value(mx.array(env.critic)), copy=False)
        t1 = time.time()
        losses = ppo.update(buf)
        t2 = time.time()
        if DIST.on and (it % 50 == 0 or os.environ.get("GEAS_DIST_CHECK")):
            # Every Mac must still hold the same weights (same code, same sync): stop loudly if not.
            flat = mx.concatenate([v.reshape(-1) for _, v in tree_flatten(ppo._both.parameters())])
            chk = mx.sum(flat * mx.arange(flat.size, dtype=mx.float32) / flat.size)
            drift = float(mx.abs(DIST.mean(chk[None])[0] - chk).item())
            if os.environ.get("GEAS_DIST_CHECK"):
                print(f"[armature-mlx] rank {DIST.rank} it {it}: weight checksum {float(chk.item()):.6f} drift {drift:.2e}", flush=True)
            if drift > 1e-3 * max(1.0, abs(float(chk.item()))):
                raise SystemExit(f"[armature-mlx] rank {DIST.rank}: weights drifted apart across Macs ({drift:.3g})")
        steps = T * N * DIST.size
        fps = steps / (t2 - t0)
        mean_rew = float(np.mean(finished_ret)) if finished_ret else 0.0
        mean_len = float(np.mean(finished_len)) if finished_len else 0.0
        if DIST.on:  # report over all Macs
            g = DIST.sum(mx.array([float(np.sum(finished_ret)), float(np.sum(finished_len)), float(len(finished_ret))]))
            sr, sl, c = g.tolist()
            mean_rew, mean_len = (sr / c, sl / c) if c else (0.0, 0.0)
        if not lead:
            continue
        elapsed = time.time() - t_start
        eta = elapsed / (it - start + 1) * (end_it - it - 1)
        print(f"Learning iteration {it}/{end_it}\n"
              f"  Computation: {fps:.0f} steps/s (collection: {t1 - t0:.3f}s, learning {t2 - t1:.3f}s)\n"
              f"  Mean action noise std: {float(np.mean(np.array(ppo.actor.std_param))):.2f}\n"
              f"  Mean value loss: {losses['value']:.4f}\n  Mean surrogate loss: {losses['surrogate']:.4f}\n"
              f"  Mean entropy loss: {losses['entropy']:.4f}\n"
              f"  Mean reward: {mean_rew:.2f}\n  Mean episode length: {mean_len:.2f}\n"
              f"  Learning rate: {ppo.lr:.6f}\n"
              f"  Grad norm max (actor / critic): {losses['grad_actor_max']:.3g} / {losses['grad_critic_max']:.3g}\n"
              f"  Max |step reward| / |return| / |raw advantage|: {rew_absmax:.3g} / {losses['returns_absmax']:.3g} / "
              f"{losses['adv_raw_absmax']:.3g}\n"
              + (f"  WARNING skipped {losses['skipped']} non-finite minibatch updates\n" if losses['skipped'] else "")
              + (f"  WARNING non-finite env values zeroed: {nonfinite}\n" if any(nonfinite.values()) else "")
              + "".join(f"  Reward_terms/{k}: {v:.4f}\n" for k, v in terms.items())
              + (f"  Episode/mean_return_rust: {ep_mean_ret:.4f}\n" if ep_count else "")
              + f"  Iteration time: {t2 - t0:.2f}s\n"
              f"  Time elapsed: {time.strftime('%H:%M:%S', time.gmtime(elapsed))}\n"
              f"  ETA: {time.strftime('%H:%M:%S', time.gmtime(eta))}", flush=True)
        with open(log_dir / "metrics.jsonl", "a") as mf:  # one line per iteration, for the desktop app
            mf.write(json.dumps({"it": it, "iters": end_it, "mean_reward": mean_rew, "mean_len": mean_len,
                                 "iter_s": round(t2 - t0, 4), "steps_per_s": round(fps), "elapsed_s": round(elapsed, 1),
                                 "eta_s": round(eta, 1), "terms": {k: round(float(v), 5) for k, v in terms.items()}}) + "\n")
        if a.save_interval and it % a.save_interval == 0:
            save(it)
    save(end_it)
    print(f"[armature-mlx] done in {time.time() - t_start:.0f} s", flush=True)
    env.close()


if __name__ == "__main__":
    main()
