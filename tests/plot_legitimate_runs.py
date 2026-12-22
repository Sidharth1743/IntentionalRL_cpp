"""ALL legitimate runs comparison — one figure covering every verified backend run:
  Intentional-AC  on HalfCheetah-v4        (5 C++ + 5 Python seeds)
  Intentional-Q   on MinAtar/Breakout-v1   (5 C++ + 5 Python seeds)
  Intentional-Q   on Atari Breakout        (5 C++ + 5 Python seeds)

Reads episodes_{cpp,python}.csv from runs/<algo>_<benchmark>* and renders
runs/legitimate_runs_comparison.png / .pdf + legitimate_runs_summary.json.

Usage: python tests/plot_legitimate_runs.py
"""

import csv
import glob
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RUNS = os.path.join(HERE, "..", "runs")

PANELS = [
    ("Intentional-AC", "HalfCheetah-v4", "intentional_ac*", "intentional_ac_python*"),
    ("Intentional-Q", "MinAtar/Breakout-v1", "intentional_q_minatar*", "intentional_q_minatar_python*"),
    ("Intentional-Q", "Atari Breakout", "intentional_q_atari*", "intentional_q_atari_python*"),
]


def load(pattern):
    runs = []
    for path in sorted(glob.glob(os.path.join(RUNS, pattern))):
        steps, rets = [], []
        with open(path) as f:
            for row in csv.DictReader(f):
                steps.append(int(row["step"]))
                rets.append(float(row["episode_return"]))
        if len(rets) >= 90:
            runs.append((np.array(steps, dtype=np.float64), np.array(rets)))
    return runs


def smooth(rets, w):
    w = max(20, min(w, len(rets) // 4))
    sm = np.convolve(rets, np.ones(w) / w, mode="valid")
    return sm, np.arange(w - 1, len(rets))


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 2, figsize=(17, 10), dpi=150)
    summary = []

    panels = [
        (axes[0][0], "HalfCheetah-v4 (Intentional-AC)", "intentional_ac/cpp_seed*",
         "intentional_ac_python/python_seed*", "episodes_cpp.csv", "episodes_python.csv", 50000),
        (axes[0][1], "MinAtar/Breakout-v1 (Intentional-Q)", "intentional_q_minatar/seed*_cpp",
         "intentional_q_minatar/seed*_python", "episodes_cpp.csv", "episodes_python.csv", 100000),
        (axes[1][0], "Atari Breakout (Intentional-Q)", "intentional_q_atari/seed*_cpp",
         "intentional_q_atari/seed*_python", "episodes_cpp.csv", "episodes_python.csv", 100000),
    ]

    bars = {}
    significance = []
    for ax, title, cpp_pat, py_pat, cpp_csv, py_csv, step_scale in panels:
        runs_cpp = load(os.path.join(cpp_pat, cpp_csv))
        runs_py = load(os.path.join(py_pat, py_csv))

        for runs, color, label in ((runs_cpp, "tab:blue", "C++ core"),
                                   (runs_py, "tab:orange", "Python reference")):
            finals = []
            first = True
            for steps, rets in runs:
                sm, xs = smooth(rets, 100)
                ax.plot(steps[xs], sm, color=color, alpha=0.4, linewidth=1.0,
                        label=(label + " runs") if first else None)
                finals.append(np.mean(rets[-100:]))
                first = False
            if finals:
                mean_f = float(np.mean(finals))
                std_f = float(np.std(finals, ddof=1)) if len(finals) > 1 else 0.0
                ax.plot([], [], color=color, linewidth=2.0,
                        label="{}: {} seeds, final-100 {:.1f} ± {:.1f}".format(
                            label, len(runs), mean_f, std_f))
                summary.append({"task": title, "backend": label, "seeds": len(runs),
                                "final100_mean": round(mean_f, 2), "final100_std": round(std_f, 2),
                                "per_seed": [round(v, 2) for v in finals]})
                key = "C++ core" if "C++" in label else "Python reference"
                bars.setdefault(title, {})[key] = (mean_f, std_f, finals, finals)
        ax.set_title(title, fontsize=11)
        ax.set_xlabel("Time step")
        ax.set_ylabel("Episodic return")
        ax.grid(True, alpha=0.3)
        ax.legend(loc="lower right", fontsize=8)

    # per-panel significance on final-100 means (both backends have >= 2 seeds)
    from scipy import stats as st
    for ax, title in ((axes[0][0], panels[0][1]), (axes[0][1], panels[1][1]),
                      (axes[1][0], panels[2][1])):
        cpp_key, py_key = "C++ core", "Python reference"
        fc = np.array(bars[title][cpp_key][3])
        fp = np.array(bars[title][py_key][3])
        tt, pt = st.ttest_ind(fp, fc, equal_var=False)
        _, pu = st.mannwhitneyu(fp, fc, alternative="two-sided")
        significance.append({"task": title, "welch_t": round(float(tt), 3),
                             "welch_p": round(float(pt), 3), "mannwhitney_p": round(float(pu), 3)})
        ax.text(0.02, 0.96, "Welch p={:.2f}  MW p={:.2f}".format(pt, pu),
                transform=ax.transAxes, fontsize=8, va="top",
                bbox=dict(boxstyle="round", facecolor="white", alpha=0.7))

    # bars panel: final-100 per seed, grouped by task
    ax = axes[1][1]
    titles = list(bars.keys())
    width = 0.35
    for j, title in enumerate(titles):
        for i, backend_label in enumerate(("C++ core", "Python reference")):
            mean_f, std_f, finals, _ = bars[title][backend_label]
            color = "tab:blue" if i == 0 else "tab:orange"
            xs = np.arange(len(titles)) + (i - 0.5) * width
            for k, v in enumerate(finals):
                ax.bar(xs[j] + (k - (len(finals) - 1) / 2) * 0.09, v, width=0.08,
                       color=color, alpha=0.55, edgecolor="white")
            ax.hlines(mean_f, xs[j] - 0.3, xs[j] + 0.3, color=color, linewidth=2.2)
            ax.text(xs[j], mean_f + (0.35 if mean_f >= 0 else -0.55),
                    "{:.1f}".format(mean_f), ha="center", fontsize=9, color=color)
    ax.set_xticks(np.arange(len(titles)))
    ax.set_xticklabels(["HalfCheetah\n(AC)", "MinAtar\n(Q)", "Atari\n(Q)"])
    ax.set_ylabel("Final-100 mean return")
    ax.set_title("Final-100 mean return per seed", fontsize=11)
    ax.grid(True, axis="y", alpha=0.3)

    fig.suptitle("IntentionalRL — C++ core vs Python reference — all legitimate runs "
                 "(100k steps per seed, single CPU thread, float32)", fontsize=13)
    fig.tight_layout()
    base = os.path.join(RUNS, "legitimate_runs_comparison")
    for ext in ("png", "pdf"):
        fig.savefig(f"{base}.{ext}")

    with open(os.path.join(RUNS, "legitimate_runs_summary.json"), "w") as f:
        json.dump({"runs": summary, "significance": significance}, f, indent=2)
    print(json.dumps(significance, indent=2))
    print(f"wrote {base}.png / .pdf")


if __name__ == "__main__":
    main()
