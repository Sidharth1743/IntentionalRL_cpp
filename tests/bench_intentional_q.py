"""Apples-to-apples benchmark for IntentionalQ: C++ core vs Python reference.

The IntentionalQ algorithm is benchmark-independent in the core; the
BENCHMARK glue (tower specs, wrapper chains, HWC->CHW move, env loops) lives
here in tests only. Both backends run the identical protocol:

  MinAtar: gym.make('MinAtar/Breakout-v1') -> RecordEpisodeStatistics ->
           NormalizeObservation -> ScaleReward           (intentional_q_minatar.py)
  Atari:   gym.make('BreakoutNoFrameskip-v4') -> RecordEpisodeStatistics ->
           NoopReset(30) -> MaxAndSkip(4) -> EpisodicLife -> FireReset ->
           Resize(84,84) -> Grayscale -> FrameStack(4) ->
           NormalizeObservation -> ScaleReward           (intentional_q_atari.py)

The Python backend uses the reference agents in float32 (the Atari reference
file sets torch float64 globally; float32 is mandated here). The C++ backend
uses intentionalrl.IntentionalQ with the benchmark's ConvSpec tower. Env
wrapper chains are identical for both backends.

Usage:
  python tests/bench_intentional_q.py --benchmark minatar --backend cpp    --seed 0 --steps 100000
  python tests/bench_intentional_q.py --benchmark minatar --backend python --seed 0 --steps 100000
  python tests/bench_intentional_q.py --plot --benchmark minatar
"""

import argparse
import csv
import glob
import json
import os
import resource
import sys
import time

import numpy as np

sys.path.insert(0, "/data/alberta_1_&_2/Intentional_RL")

BENCH = {
    "minatar": {
        "env": "MinAtar/Breakout-v1",
        "shape": (4, 10, 10),          # CHW (env observation is HWC -> moved)
        "env_layout": "hwc",
        "n_actions": 3,
        "conv_specs": [(16, 3, 1)],
        "hidden": 128,
        "exploration_fraction": 0.2,
        "eta_value": 0.25,
    },
    "atari": {
        "env": "BreakoutNoFrameskip-v4",
        "shape": (4, 84, 84),          # CHW (FrameStack already channels-first)
        "env_layout": "chw",
        "n_actions": 4,
        "conv_specs": [(32, 8, 5), (64, 4, 3), (64, 3, 2)],
        "hidden": 256,
        "exploration_fraction": 0.05,
        "eta_value": 0.25,
    },
}


def make_env(backend, benchmark, gamma):
    import gymnasium as gym
    from stable_baselines3.common.atari_wrappers import (
        EpisodicLifeEnv, FireResetEnv, MaxAndSkipEnv, NoopResetEnv)

    cfg = BENCH[benchmark]
    if benchmark == "minatar":
        from minatar.gym import register_envs
        register_envs()
        env = gym.make(cfg["env"])
    else:
        import ale_py
        gym.register_envs(ale_py)
        env = gym.make(cfg["env"])
    env = gym.wrappers.RecordEpisodeStatistics(env)
    if benchmark == "atari":
        env = NoopResetEnv(env, noop_max=30)
        env = MaxAndSkipEnv(env, skip=4)
        env = EpisodicLifeEnv(env)
        if "FIRE" in env.unwrapped.get_action_meanings():
            env = FireResetEnv(env)
        env = gym.wrappers.ResizeObservation(env, (84, 84))
        env = gym.wrappers.GrayScaleObservation(env)
        env = gym.wrappers.FrameStack(env, 4)
    if backend == "python":
        # reference env wrappers: normalize/scale happen inside the chain
        from normalization_wrappers import NormalizeObservation, ScaleReward
        env = NormalizeObservation(env)
        env = ScaleReward(env, gamma=gamma)
    return env, cfg


class NormalizeScale:
    """NormalizeObservation + ScaleReward math on the C++ core (cpp backend
    only; the python backend gets identical math from the reference gym
    wrappers attached to the env)."""

    def __init__(self, benchmark, gamma):
        self._shape = list(BENCH[benchmark]["shape"])
        import intentionalrl as irl
        self.norm = irl.NormalizeObservation(self._shape)
        self.scaler = irl.ScaleReward(gamma, 1e-8, 1)
        self.core = irl

    def normalize(self, obs):
        flat = np.ascontiguousarray(obs, dtype=np.float32).reshape(-1)
        out = self.norm.normalize_array(flat.reshape(self._shape))
        return np.asarray(out)

    def scale(self, reward, terminated):
        return self.scaler.scale([float(reward)], [1.0 if terminated else 0.0])[0]


class RefQ:
    """Python reference agent (intentional_q_minatar.py / intentional_q_atari.py
    algorithm and tower, float32 for the apples-to-apples run)."""

    def __init__(self, cfg, n_channels, hidden, total_steps, gamma, lamda, eta_value,
                 epsilon_target, epsilon_start, exploration_fraction):
        import torch
        import torch.nn as nn
        import torch.nn.functional as F
        self.torch = torch

        class LN(nn.Module):
            def forward(self, inp):
                return F.layer_norm(inp, inp.size())

        blocks = [nn.Conv2d(n_channels, cfg["conv_specs"][0][0], cfg["conv_specs"][0][1],
                            stride=cfg["conv_specs"][0][2]), LN(), nn.LeakyReLU()]
        c_in = cfg["conv_specs"][0][0]
        h = cfg["shape"][1]
        w = cfg["shape"][2]
        h = (h - cfg["conv_specs"][0][1]) // cfg["conv_specs"][0][2] + 1
        w = (w - cfg["conv_specs"][0][1]) // cfg["conv_specs"][0][2] + 1
        for oc, k, st in cfg["conv_specs"][1:]:
            blocks += [nn.Conv2d(c_in, oc, k, stride=st), LN(), nn.LeakyReLU()]
            c_in = oc
            h = (h - k) // st + 1
            w = (w - k) // st + 1
        flat = c_in * h * w
        blocks += [nn.Flatten(start_dim=0), nn.Linear(flat, hidden), LN(), nn.LeakyReLU(),
                   nn.Linear(hidden, cfg["n_actions"])]

        def initialize_weights(m):
            from sparse_init import sparse_init
            if isinstance(m, (nn.Linear, nn.Conv2d)):
                sparse_init(m.weight, sparsity=0.9)
                m.bias.data.fill_(0.0)

        self.network = nn.Sequential(*blocks)
        self.network.apply(initialize_weights)
        from optimizer import IntentionalOptimizerValue as Optimizer
        self.optimizer = Optimizer(list(self.network.parameters()), gamma=gamma, lamda=lamda, eta=eta_value)
        self.n_actions = cfg["n_actions"]
        self.gamma = gamma
        self.epsilon_target = epsilon_target
        self.epsilon_start = epsilon_start
        self.epsilon = epsilon_start
        self.exploration_fraction = exploration_fraction
        self.total_steps = total_steps
        self.time_step = 0
        self.rng = np.random.default_rng()

    def q(self, s_chw):
        torch = self.torch
        with torch.no_grad():
            return self.network(torch.tensor(np.array(s_chw), dtype=torch.float))

    def sample_action(self, s_chw):
        torch = self.torch
        self.time_step += 1
        slope = (self.epsilon_target - self.epsilon_start) / (self.exploration_fraction * self.total_steps)
        self.epsilon = max(slope * self.time_step + self.epsilon_start, self.epsilon_target)
        q_values = self.q(s_chw)
        greedy = int(torch.argmax(q_values).item())
        if self.rng.random() < self.epsilon:
            random_action = int(self.rng.integers(0, self.n_actions))
            return random_action, random_action != greedy
        return greedy, False

    def update_params(self, s_chw, a, r, sp_chw, done, is_nongreedy):
        torch = self.torch
        done_mask = 0 if done else 1
        ts = torch.tensor(np.array(s_chw), dtype=torch.float)
        tsp = torch.tensor(np.array(sp_chw), dtype=torch.float)
        ta = torch.tensor(a, dtype=torch.long)
        q_sa = self.network(ts)[a]
        max_q = torch.max(self.network(tsp))
        td_target = r + self.gamma * max_q * done_mask
        delta = td_target - q_sa
        self.optimizer.zero_grad()
        q_sa.backward()
        self.optimizer.step(delta.item(), reset=(done or is_nongreedy))
        return float(delta.item())


def run(backend, benchmark, seed, steps, out_root):
    import gymnasium as gym
    import intentionalrl as irl

    cfg = BENCH[benchmark]
    c, h, w = cfg["shape"]
    env, _ = make_env(backend, benchmark, 0.99)
    normscale = NormalizeScale(benchmark, 0.99) if backend == "cpp" else None

    if backend == "cpp":
        agent = irl.IntentionalQ(c, h, w, cfg["n_actions"],
                                 [irl.ConvSpec(*s) for s in cfg["conv_specs"]], cfg["hidden"],
                                 0.99, 0.8, cfg["eta_value"], 0.01, 1.0,
                                 cfg["exploration_fraction"], steps, seed)
    else:
        import torch
        torch.manual_seed(seed)
        np.random.seed(seed)
        agent = RefQ(cfg, c, cfg["hidden"], steps, 0.99, 0.8, cfg["eta_value"],
                     0.01, 1.0, cfg["exploration_fraction"])

    def to_state(obs):
        """Env layout -> normalized -> float32 CHW numpy (C-contiguous), fed to
        the C++ core through the zero-copy numpy boundary."""
        obs = np.asarray(obs, dtype=np.float32)
        if cfg["env_layout"] == "hwc":
            obs = obs.reshape(h, w, c).transpose(2, 0, 1)
        return np.ascontiguousarray(obs)

    returns, term_steps = [], []
    s, _ = env.reset(seed=seed)
    s = to_state(s)

    loop0, times0 = time.perf_counter(), os.times()
    for t in range(1, steps + 1):
        if backend == "cpp":
            a, is_nongreedy = agent.sample_action_array(s)
        else:
            a, is_nongreedy = agent.sample_action(s)
        s_prime, r, terminated, truncated, info = env.step(a)
        if benchmark == "minatar":
            done = terminated or truncated
        else:
            done = terminated  # intentional_q_atari.py passes terminated only
        if backend == "cpp":
            s_prime = to_state(normscale.normalize(s_prime))
            r = float(normscale.scale(r, terminated))
            d = agent.update_params_array(s, a, float(r), s_prime, done, is_nongreedy)
        else:
            s_prime = to_state(s_prime)
            d = agent.update_params(s, a, r, s_prime, done, is_nongreedy)
        s = s_prime
        if info and "episode" in info:
            ret = float(np.asarray(info["episode"]["r"]).reshape(-1)[0])
            returns.append(ret)
            term_steps.append(t)
            # the reference's NormalizeObservation wrapper normalizes the
            # reset observation too (both backends must see normalized states)
            obs = env.reset()[0]
            s = to_state(normscale.normalize(obs) if backend == "cpp" else obs)
    loop_seconds = time.perf_counter() - loop0
    cpu = os.times()
    env.close()

    final100 = float(np.mean(returns[-100:])) if returns else float("nan")
    stats = {
        "algorithm": "intentional_q", "task": cfg["env"], "domain": benchmark,
        "backend": backend, "seed": seed, "steps": steps, "episodes": len(returns),
        "mean_return": float(np.mean(returns)) if returns else float("nan"),
        "final_100_mean_return": final100,
        "logical_cpu": os.cpu_count(), "threads": len(os.sched_getaffinity(0)),
        "loop_seconds": loop_seconds, "loop_steps_per_second": steps / loop_seconds,
        "cpu_user_seconds": cpu.user - times0.user, "cpu_system_seconds": cpu.system - times0.system,
        "peak_rss_mib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0,
    }

    out_dir = os.path.join(out_root, f"intentional_q_{benchmark}", f"seed{seed}_{backend}")
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, f"episodes_{backend}.csv"), "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["step", "episode_return", "episode_length"])
        for step, ret in zip(term_steps, returns):
            writer.writerow([step, ret, ""])
    with open(os.path.join(out_dir, f"compute_stats_{backend}.json"), "w") as f:
        json.dump(stats, f, indent=2)
    print(f"DONE {benchmark}/{backend}/seed{seed}: final-100 {final100:+.1f}, "
          f"{stats['loop_steps_per_second']:.0f} steps/s, {stats['peak_rss_mib']:.0f} MiB")


def plot(benchmark, out_root, steps_total):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from scipy import stats as st

    def collect(backend):
        pattern = os.path.join(out_root, f"intentional_q_{benchmark}",
                               f"seed*_{backend}", f"episodes_{backend}.csv")
        runs = []
        for path in sorted(glob.glob(pattern)):
            steps, rets = [], []
            with open(path) as f:
                for row in csv.DictReader(f):
                    steps.append(int(row["step"]))
                    rets.append(float(row["episode_return"]))
            if len(rets) >= 90:
                runs.append((np.array(steps, dtype=np.float64), np.array(rets)))
        return runs

    data = [(b, collect(b)) for b in ("cpp", "python")]
    if any(not runs for _, runs in data):
        print("missing runs for a backend; collect both first")
        sys.exit(1)

    f_cpp = np.array([np.mean(r[1][-100:]) for r in data[0][1]])
    f_py = np.array([np.mean(r[1][-100:]) for r in data[1][1]])
    t, p_t = st.ttest_ind(f_py, f_cpp, equal_var=False)
    _, p_u = st.mannwhitneyu(f_py, f_cpp, alternative="two-sided")

    # common grid: fraction of training, skipping the smoothing warm-in
    grid = np.linspace(0.1, 1.0, 91)

    def curves(runs):
        per_seed = []
        for steps, rets in runs:
            w = max(20, len(rets) // 20)
            sm = np.convolve(rets, np.ones(w) / w, mode="valid")
            xf = steps[w - 1:] / steps[-1]
            per_seed.append(np.interp(grid, xf, sm))
        mat = np.vstack(per_seed)
        return mat.mean(axis=0), mat.std(axis=0), mat

    fig, ax = plt.subplots(figsize=(9, 5), dpi=150)
    for (backend, runs), color, label in ((data[0], "tab:blue", "C++ core (float32)"),
                                          (data[1], "tab:orange", "Python reference (PyTorch, float32)")):
        mean, std, mat = curves(runs)
        final = f_cpp.mean() if backend == "cpp" else f_py.mean()
        fs = f_cpp.std(ddof=1) if backend == "cpp" else f_py.std(ddof=1)
        for row in mat:
            ax.plot(grid * steps_total, row, color=color, alpha=0.2, linewidth=0.7)
        ax.fill_between(grid * steps_total, mean - std, mean + std, color=color, alpha=0.15)
        ax.plot(grid * steps_total, mean, color=color, linewidth=2.2,
                label="{} — {} seeds, final-100 {:.1f} ± {:.1f}".format(label, len(runs), final, fs))
    ax.set_xlabel("Time step")
    ax.set_ylabel("Episodic return")
    ax.set_title(f"Intentional-Q on {BENCH[benchmark]['env']} — C++ core vs Python reference\n"
                 f"({steps_total} steps per seed, single CPU thread, float32)")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="lower right", fontsize=9)
    fig.tight_layout()
    base = os.path.join(out_root, f"intentional_q_{benchmark}", "learning_curves")
    for ext in ("png", "pdf"):
        fig.savefig(f"{base}.{ext}")

    summary = {
        "cpp": {"n": len(f_cpp), "final100_mean": float(f_cpp.mean()), "final100_std": float(f_cpp.std(ddof=1)),
                "per_seed": f_cpp.tolist()},
        "python": {"n": len(f_py), "final100_mean": float(f_py.mean()), "final100_std": float(f_py.std(ddof=1)),
                   "per_seed": f_py.tolist()},
        "welch_t": float(t), "welch_p": float(p_t), "mannwhitney_p": float(p_u),
    }
    with open(os.path.join(out_root, f"intentional_q_{benchmark}", "comparison_stats.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps({"cpp": summary["cpp"], "python": summary["python"],
                      "welch_p": summary["welch_p"], "mannwhitney_p": summary["mannwhitney_p"]}, indent=2))
    print(f"wrote {base}.png / .pdf")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="IntentionalQ benchmark: C++ vs Python")
    parser.add_argument("--benchmark", choices=["minatar", "atari"], default="minatar")
    parser.add_argument("--backend", choices=["cpp", "python"], default="cpp")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--steps", type=int, default=100000)
    parser.add_argument("--out_root", type=str,
                        default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "runs"))
    parser.add_argument("--plot", action="store_true", help="aggregate runs and render the comparison")
    args = parser.parse_args()
    if args.plot:
        plot(args.benchmark, args.out_root, args.steps)
    else:
        run(args.backend, args.benchmark, args.seed, args.steps, args.out_root)
