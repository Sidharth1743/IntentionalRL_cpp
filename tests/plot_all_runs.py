"""ALL-RUNS comparison figure: every C++/Python Intentional-Q run, both benchmarks.

Reads every runs/intentional_q_<benchmark>*/episodes_{cpp,python}.csv and renders:
  runs/all_runs_comparison.png / .pdf
    panel 1: MinAtar — every individual run + mean ± std band per backend
    panel 2: Atari — same
    panel 3: final-100 means per seed (grouped bars) + aggregate table

Usage: python tests/plot_all_runs.py [--steps 100000]
"""

import argparse
import csv
import glob
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RUNS = os.path.join(HERE, "..", "runs")
BENCH = {"minatar": "MinAtar/Breakout-v1", "atari": "BreakoutNoFrameskip-v4"}


def load(backend, benchmark):
    runs = []
    for path in sorted(glob.glob(os.path.join(RUNS, f"intentional_q_{benchmark}",
                                              f"seed*_{backend}", f"episodes_{backend}.csv"))):
        steps, rets = [], []
        with open(path) as f:
            for row in csv.DictReader(f):
                steps.append(int(row["step"]))
                rets.append(float(row["episode_return"]))
        if len(rets) >= 90:
            runs.append((np.array(steps, dtype=np.float64), np.array(rets)))
    return runs


def smooth(x, w):
    w = max(20, min(w, len(x) // 4))
    return np.convolve(x, np.ones(w) / w, mode="valid"), np.arange(w - 1, len(x))


def main(steps_total):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colors = {"cpp": "tab:blue", "python": "tab:orange"}
    names = {"cpp": "C++ core", "python": "Python reference"}

    fig, axes = plt.subplots(1, 3, figsize=(20, 5.2), dpi=150,
                             gridspec_kw={"width_ratios": [1.15, 1.15, 0.8]})
    summary_rows = []

    for ax, benchmark in zip(axes[:2], ("minatar", "atari")):
        for backend in ("cpp", "python"):
            color = colors[backend]
            runs = load(backend, benchmark)
            finals = []
            first = True
            for steps, rets in runs:
                sm, xs = smooth(rets, 100)
                ax.plot(steps[xs], sm, color=color, alpha=0.45, linewidth=1.0,
                        label=(names[backend] + " runs") if first else None)
                finals.append(np.mean(rets[-100:]))
                first = False
            mean_final = float(np.mean(finals)) if finals else float("nan")
            std_final = float(np.std(finals, ddof=1)) if len(finals) > 1 else float("nan")
            summary_rows.append((benchmark, backend, len(runs), mean_final, std_final))
            ax.plot([], [], color=color, linewidth=2.0,
                    label="{}: {} seeds, final-100 {:.1f} ± {:.1f}".format(
                        names[backend], len(runs), mean_final, std_final))
        ax.set_title(BENCH[benchmark])
        ax.set_xlabel("Time step")
        ax.set_ylabel("Episodic return")
        ax.grid(True, alpha=0.3)
        ax.legend(loc="lower right", fontsize=8)

    # panel 3: final-100 grouped bars
    ax = axes[2]
    labels, cpp_vals, py_vals = [], [], []
    for benchmark in ("minatar", "atari"):
        runs_c = load("cpp", benchmark)
        runs_p = load("python", benchmark)
        if runs_c:
            cpp_vals.append([np.mean(r[1][-100:]) for r in runs_c])
        else:
            cpp_vals.append([])
        if runs_p:
            py_vals.append([np.mean(r[1][-100:]) for r in runs_p])
        else:
            py_vals.append([])
        labels.append(BENCH[benchmark].split("NoFrameskip")[0])
    width = 0.35
    for i, (vals, color, label) in enumerate(((cpp_vals, "tab:blue", "C++ core"),
                                              (py_vals, "tab:orange", "Python reference"))):
        for j, seed_vals in enumerate(vals):
            xs = np.arange(len(labels)) + (i - 0.5) * width
            for k, v in enumerate(seed_vals):
                ax.bar(xs[j] + (k - (len(seed_vals) - 1) / 2) * 0.08, v, width=0.075,
                       color=color, alpha=0.55, edgecolor="white")
            if seed_vals:
                ax.hlines(np.mean(seed_vals), xs[j] - 0.28, xs[j] + 0.28,
                          color=color, linewidth=2.0)
    ax.set_xticks(np.arange(len(labels)))
    ax.set_xticklabels(labels)
    ax.set_ylabel("Final-100 mean return")
    ax.set_title("Final-100 mean return per seed (bar = seed, line = mean)")
    ax.grid(True, axis="y", alpha=0.3)

    fig.suptitle("Intentional-Q — C++ core vs Python reference — all runs "
                 "(100k steps per seed, single CPU thread, float32)", fontsize=12)
    fig.tight_layout()
    base = os.path.join(RUNS, "all_runs_comparison")
    for ext in ("png", "pdf"):
        fig.savefig(f"{base}.{ext}")
    print(f"wrote {base}.png / .pdf")

    rows = []
    for benchmark in ("minatar", "atari"):
        for backend in ("cpp", "python"):
            vals = (cpp_vals if backend == "cpp" else py_vals)[("minatar", "atari").index(benchmark)]
            rows.append({"benchmark": benchmark, "backend": backend,
                         "seeds": len(vals),
                         "final100_mean": round(float(np.mean(vals)), 2) if vals else None,
                         "final100_std": round(float(np.std(vals, ddof=1)), 2) if len(vals) > 1 else None,
                         "per_seed": [round(v, 2) for v in vals]})
    with open(os.path.join(RUNS, "all_runs_summary.json"), "w") as f:
        json.dump(rows, f, indent=2)
    print(json.dumps(rows, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=100000)
    args = parser.parse_args()
    main(args.steps)
