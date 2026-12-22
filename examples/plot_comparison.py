"""Multi-seed comparison: C++ core vs Python (PyTorch) reference.

Globs every run directory:
  runs/intentional_ac*/episodes_cpp.csv      -> C++ seeds
  runs/intentional_ac_python*/episodes_python.csv -> Python seeds
Renders learning_curves.png/.pdf (per-seed smoothed curves + mean +/- std band
per backend) and prints final-100 statistics with Welch's t-test and
Mann-Whitney U.
"""

import glob
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RUNS = os.path.join(HERE, "..", "runs")


def load(path):
    steps, rets = [], []
    import csv
    with open(path) as f:
        for row in csv.DictReader(f):
            steps.append(int(row["step"]))
            rets.append(float(row["episode_return"]))
    return np.array(steps), np.array(rets)


def smooth(x, w=20):
    if len(x) < w:
        return x
    return np.convolve(x, np.ones(w) / w, mode="valid")


def collect(pattern, csv_name):
    out = []
    for path in sorted(glob.glob(os.path.join(RUNS, pattern, csv_name))):
        _, rets = load(path)
        if len(rets) >= 90:  # ignore partial runs
            out.append(rets)
    return out


def main():
    cpp = collect("intentional_ac*", "episodes_cpp.csv")
    py = collect("intentional_ac_python*", "episodes_python.csv")
    print(f"collected {len(cpp)} C++ seeds and {len(py)} Python seeds")
    if not cpp or not py:
        sys.exit(1)

    def final100(runs):
        return np.array([np.mean(r[-100:]) for r in runs])

    f_cpp, f_py = final100(cpp), final100(py)
    from scipy import stats as st
    t, p_t = st.ttest_ind(f_py, f_cpp, equal_var=False)
    u, p_u = st.mannwhitneyu(f_py, f_cpp, alternative="two-sided")

    print(f"\nfinal-100 mean return over {len(f_cpp)} C++ seeds:  "
          f"{f_cpp.mean():+.1f} +/- {f_cpp.std(ddof=1):.1f}  (per-seed: "
          + ", ".join(f"{v:+.1f}" for v in f_cpp) + ")")
    print(f"final-100 mean return over {len(f_py)} Python seeds: "
          f"{f_py.mean():+.1f} +/- {f_py.std(ddof=1):.1f}  (per-seed: "
          + ", ".join(f"{v:+.1f}" for v in f_py) + ")")
    print(f"Welch t-test:  t={t:.3f}, p={p_t:.3f}")
    print(f"Mann-Whitney U: p={p_u:.3f}")

    summary = {
        "cpp": {"n": len(f_cpp), "final100_mean": float(f_cpp.mean()),
                "final100_std": float(f_cpp.std(ddof=1)), "per_seed": f_cpp.tolist()},
        "python": {"n": len(f_py), "final100_mean": float(f_py.mean()),
                   "final100_std": float(f_py.std(ddof=1)), "per_seed": f_py.tolist()},
        "welch_t": float(t), "welch_p": float(p_t), "mannwhitney_p": float(p_u),
    }
    with open(os.path.join(RUNS, "comparison_stats.json"), "w") as f:
        json.dump(summary, f, indent=2)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(9, 5), dpi=150)
    for runs, color, label in ((cpp, "tab:blue", "C++ core (float32)"),
                               (py, "tab:orange", "Python reference (PyTorch, float32)")):
        smooths = []
        for r in runs:
            s = smooth(r, 20)
            smooths.append(s)
            ax.plot((np.arange(len(s)) + 20) * 1000, s, color=color, alpha=0.25, linewidth=0.8)
        mat = np.vstack([np.pad(s, (0, max(0, max(len(x) for x in smooths) - len(s))), constant_values=np.nan)
                         for s in smooths])
        mean = np.nanmean(mat, axis=0)
        std = np.nanstd(mat, axis=0)
        xs = np.arange(len(mean)) + 20
        ax.fill_between(xs * 1000, mean - std, mean + std, color=color, alpha=0.15)
        ax.plot(xs * 1000, mean, color=color, linewidth=2.2,
                label="{} — {} seeds, final-100 {:.0f} ± {:.0f}".format(
                    label, len(runs), np.mean([np.mean(r[-100:]) for r in runs]),
                    np.std([np.mean(r[-100:]) for r in runs], ddof=1)))
    ax.set_xlabel("Time step")
    ax.set_ylabel("Episodic return")
    ax.set_title("Intentional-AC on HalfCheetah-v4 — C++ core vs Python reference\n"
                 "(100k steps per seed, single CPU thread, float32)")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="upper left", fontsize=9)
    fig.tight_layout()
    base = os.path.join(RUNS, "intentional_ac", "learning_curves")
    for ext in ("png", "pdf"):
        fig.savefig(f"{base}.{ext}")
    print(f"\nwrote {base}.png / .pdf and runs/comparison_stats.json")


if __name__ == "__main__":
    main()
