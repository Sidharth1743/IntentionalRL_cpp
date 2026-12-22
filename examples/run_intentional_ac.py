"""Run the C++ Intentional-AC agent on a Gymnasium continuous-control task.

Mirrors Intentional_RL/intentional_ac.py's main(): gymnasium env chain
(FlattenObservation -> RecordEpisodeStatistics -> ClipAction) followed by
driver-side ScaleReward / NormalizeObservation whose math lives in the C++
core. Saves streamx-style artifacts into --out_dir:

  episodes_cpp.csv    step,episode_return,episode_length per finished episode
  metrics.csv         one row: score + compute-resource columns (streamx schema)
  compute_stats.json  the same numbers plus hyperparameters
  seed_<seed>.pkl     (returns, term_time_steps, env_name), reference format
  learning_curves.png / .pdf

Example (100k steps on the reference default env):
  python examples/run_intentional_ac.py --total_steps 100000
"""

import argparse
import csv
import json
import os
import pickle
import resource
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))


class ScaleRewardDriver:
    """normalization_wrappers.ScaleReward math (gym wrapper part stays here)."""

    def __init__(self, core, gamma):
        self.scaler = core.ScaleReward(gamma, 1e-8, 1)

    def scale(self, reward, terminated):
        return self.scaler.scale([float(reward)], [1.0 if terminated else 0.0])[0]


class NormalizeObservationDriver:
    """normalization_wrappers.NormalizeObservation math (single env)."""

    def __init__(self, core, obs_shape, epsilon=1e-8):
        self.normalizer = core.NormalizeObservation(list(obs_shape), epsilon)
        self.core = core

    def normalize(self, obs):
        t = self.core.Tensor([float(v) for v in obs], [len(obs)])
        return np.asarray(self.normalizer.normalize(t).values, dtype=np.float64)


def tensor1d(core, x):
    return core.Tensor([float(v) for v in x], [len(x)])


def peak_rss_mib():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0  # Linux KiB


def main():
    parser = argparse.ArgumentParser(description="Intentional AC(lambda), C++ core")
    parser.add_argument("--env_name", type=str, default="HalfCheetah-v4")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--total_steps", type=int, default=100_000)
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--lamda", type=float, default=0.8)
    parser.add_argument("--entropy_coeff", type=float, default=0.01)
    parser.add_argument("--eta_policy", type=float, default=0.05)
    parser.add_argument("--eta_value", type=float, default=0.5)
    parser.add_argument("--hidden_size", type=int, default=128)
    parser.add_argument("--out_dir", type=str, default=None,
                        help="defaults to runs/intentional_ac/cpp_seed<seed>")
    parser.add_argument("--debug", action="store_true")
    args = parser.parse_args()
    if args.out_dir is None:
        args.out_dir = f"runs/intentional_ac/cpp_seed{args.seed}"

    import gymnasium as gym

    import intentionalrl as core  # float32 core (see src/cpp/Real.h history: float only)

    process_wall_start = time.perf_counter()
    times_start = os.times()

    env = gym.make(args.env_name)
    env = gym.wrappers.FlattenObservation(env)
    env = gym.wrappers.RecordEpisodeStatistics(env)
    env = gym.wrappers.ClipAction(env)
    reward_scaler = ScaleRewardDriver(core, args.gamma)
    obs_normalizer = NormalizeObservationDriver(core, env.observation_space.shape)

    agent = core.IntentionalAC(n_obs=env.observation_space.shape[0],
                               n_actions=env.action_space.shape[0],
                               hidden_size=args.hidden_size, gamma=args.gamma,
                               lamda=args.lamda, eta_policy=args.eta_policy,
                               eta_value=args.eta_value, seed=args.seed)

    returns, term_time_steps = [], []
    s, _ = env.reset(seed=args.seed)
    s = obs_normalizer.normalize(s)

    loop_start = time.perf_counter()
    for t in range(1, args.total_steps + 1):
        a = agent.sample_action(tensor1d(core, s))
        s_prime, r, terminated, truncated, info = env.step(np.asarray(a, dtype=np.float32))
        done = terminated or truncated
        # the reference's NormalizeObservation wrapper normalizes the next
        # state BEFORE the agent sees it (both for the update and for the
        # next action), exactly replicated here
        s_prime = obs_normalizer.normalize(s_prime)
        agent.update_params(tensor1d(core, s), a, float(r), tensor1d(core, s_prime), done, terminated,
                            args.entropy_coeff)
        s = s_prime
        if done:
            episode_return = float(np.asarray(info["episode"]["r"]).reshape(-1)[0])
            episode_length = int(np.asarray(info["episode"].get("l", 0)).reshape(-1)[0])
            returns.append(episode_return)
            term_time_steps.append(t)
            if args.debug:
                print("Episodic Return: {}, Time Step {}".format(episode_return, t))
            s, _ = env.reset()
            s = obs_normalizer.normalize(s)
    loop_seconds = time.perf_counter() - loop_start
    env.close()

    times_end = os.times()
    cpu_user = times_end.user - times_start.user
    cpu_system = times_end.system - times_start.system
    process_wall_seconds = time.perf_counter() - process_wall_start

    episodes = len(returns)
    final100 = float(np.mean(returns[-100:])) if returns else float("nan")
    stats = {
        "algorithm": "intentional_ac",
        "task": args.env_name,
        "domain": "continuous",
        "backend": "cpp",
        "seed": args.seed,
        "steps": args.total_steps,
        "episodes": episodes,
        "mean_return": float(np.mean(returns)) if returns else float("nan"),
        "final_100_mean_return": final100,
        "logical_cpu": os.cpu_count(),
        "threads": len(os.sched_getaffinity(0)),
        "loop_seconds": loop_seconds,
        "loop_steps_per_second": args.total_steps / loop_seconds,
        "process_wall_seconds": process_wall_seconds,
        "cpu_user_seconds": cpu_user,
        "cpu_system_seconds": cpu_system,
        "cpu_total_seconds": cpu_user + cpu_system,
        "peak_rss_mib": peak_rss_mib(),
        "gamma": args.gamma,
        "lamda": args.lamda,
        "entropy_coeff": args.entropy_coeff,
        "eta_policy": args.eta_policy,
        "eta_value": args.eta_value,
        "hidden_size": args.hidden_size,
    }

    os.makedirs(args.out_dir, exist_ok=True)

    with open(os.path.join(args.out_dir, "episodes_cpp.csv"), "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["step", "episode_return", "episode_length"])
        for step, ret in zip(term_time_steps, returns):
            writer.writerow([step, ret, None])

    columns = ["algorithm", "task", "domain", "backend", "seed", "steps", "episodes",
               "mean_return", "final_100_mean_return", "logical_cpu", "threads",
               "loop_seconds", "loop_steps_per_second", "process_wall_seconds",
               "cpu_user_seconds", "cpu_system_seconds", "cpu_total_seconds", "peak_rss_mib"]
    with open(os.path.join(args.out_dir, "metrics.csv"), "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerow(stats)

    with open(os.path.join(args.out_dir, "compute_stats.json"), "w") as f:
        json.dump(stats, f, indent=2)

    with open(os.path.join(args.out_dir, "seed_{}.pkl".format(args.seed)), "wb") as f:
        pickle.dump((returns, term_time_steps, args.env_name), f)

    # Learning curve, streamx-style (raw returns + smoothed mean + final-100 line).
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8, 4.5), dpi=150)
    ax.plot(term_time_steps, returns, color="0.75", linewidth=0.8, label="Episode return")
    if episodes >= 5:
        window = min(20, episodes)
        smoothed = np.convolve(returns, np.ones(window) / window, mode="valid")
        ax.plot(term_time_steps[window - 1:], smoothed, color="tab:blue", linewidth=1.8,
                label="{}-episode moving average".format(window))
    if episodes:
        ax.axhline(final100, color="tab:red", linestyle="--", linewidth=1.2,
                   label="Final-100 mean = {:.1f}".format(final100))
    ax.set_xlabel("Time step")
    ax.set_ylabel("Episodic return")
    ax.set_title("Intentional-AC (C++) on {} — {} steps, seed {}".format(
        args.env_name, args.total_steps, args.seed))
    ax.grid(True, alpha=0.3)
    ax.legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(args.out_dir, "learning_curves.{}".format(ext)))
    plt.close(fig)

    print(json.dumps({k: stats[k] for k in
                      ["task", "seed", "steps", "episodes", "mean_return", "final_100_mean_return",
                       "loop_seconds", "loop_steps_per_second", "cpu_total_seconds",
                       "peak_rss_mib"]}, indent=2))
    print("Artifacts in {}".format(os.path.abspath(args.out_dir)))


if __name__ == "__main__":
    main()
