"""Draw the step 7 figure from the raw results.

Needs matplotlib and signalfloor (pip install matplotlib signalfloor).

    python scripts/plot_step7.py results/step7_kaggle_Tesla_T4_20261224-060246.json figures/batch_vs_seed.png
"""
import itertools
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

TEXT, TEXT_2, GRID = "#191919", "#666666", "#e5e5e5"
SAME, DIFF = "#257de0", "#f47230"


def compare(a_records, b_records, tmp):
    """Run signalfloor on two lists of {"id", "score"} records."""
    pa, pb = Path(tmp) / "a.jsonl", Path(tmp) / "b.jsonl"
    pa.write_text("".join(json.dumps(r) + "\n" for r in a_records))
    pb.write_text("".join(json.dumps(r) + "\n" for r in b_records))
    exe = shutil.which("signalfloor")
    if exe is None:
        sys.exit("signalfloor not found. pip install signalfloor")
    out = subprocess.run([exe, "compare", str(pa), str(pb), "--format", "json", "--seed", "0"],
                         capture_output=True, text=True)
    return json.loads(out.stdout)


def flips(a, b):
    sa = {r["id"]: r["score"] for r in a}
    return sum(sa[r["id"]] != r["score"] for r in b)


def main(results_path, out_path):
    d = json.load(open(results_path))
    runs, seeds = d["runs"], d["seeds"]
    c_a, c_b = d["chunks"]
    ev = {name: r["eval"] for name, r in runs.items()}

    with tempfile.TemporaryDirectory() as tmp:
        pairs = [compare(ev[f"s{s}_c{c_a}"], ev[f"s{s}_c{c_b}"], tmp) for s in seeds]
    same = [flips(ev[f"s{s}_c{c_a}"], ev[f"s{s}_c{c_b}"]) for s in seeds]
    diff = [flips(ev[f"s{a}_c{c}"], ev[f"s{b}_c{c}"]) for c in (c_a, c_b) for a, b in itertools.combinations(seeds, 2)]
    n_q = len(ev["base"])

    plt.rcParams.update({"font.size": 10, "text.color": TEXT, "axes.labelcolor": TEXT_2,
                         "xtick.color": TEXT_2, "ytick.color": TEXT_2, "axes.edgecolor": GRID})
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.2), gridspec_kw={"width_ratios": [1.25, 1], "wspace": 0.45})

    # left: each same seed pair, change in accuracy with signalfloor's 95% bounds
    for i, (s, p) in enumerate(zip(seeds, pairs)):
        y = len(seeds) - 1 - i
        lo, hi, delta = 100 * p["bound_low"], 100 * p["bound_high"], 100 * p["delta"]
        ax1.plot([lo, hi], [y, y], color=SAME, lw=2, solid_capstyle="round", zorder=2)
        significant = p["verdict"] in ("regression", "improvement")
        ax1.scatter([delta], [y], s=64, zorder=3, color=SAME if significant else "white",
                    edgecolor=SAME, linewidth=2)
        ax1.text(10.4, y, p["verdict"], va="center", ha="left", color=TEXT if significant else TEXT_2,
                 fontweight="bold" if significant else "normal")
    ax1.axvline(0, color=TEXT_2, lw=1, zorder=1)
    ax1.set_yticks(range(len(seeds)))
    ax1.set_yticklabels([f"seed {s}" for s in reversed(seeds)])
    ax1.set_xlim(-10, 14.5)
    ax1.set_xticks(range(-10, 11, 5))
    ax1.set_ylim(-0.6, len(seeds) - 0.4)
    ax1.set_xlabel(f"accuracy at {c_b} minus {c_a} rollouts per call (points, with 95% bounds)")
    ax1.set_title(f"Same seed, only the batch size changes", loc="left", fontsize=11, color=TEXT, pad=10)
    ax1.grid(axis="x", color=GRID, lw=0.8)
    ax1.set_axisbelow(True)

    # right: questions whose score flipped, same seed vs different seeds
    rows = [(f"same seed,\n{c_a} vs {c_b} per call", same, SAME), ("different seeds,\nsame batch size", diff, DIFF)]
    for j, (label, vals, color) in enumerate(rows):
        y = 1 - j
        jitter = [((k * 3) % 7 - 3) * 0.05 for k in range(len(vals))]
        ax2.scatter(vals, [y + t for t in jitter], s=36, color=color, edgecolor="white", linewidth=1.5, zorder=3)
        m = sum(vals) / len(vals)
        ax2.plot([m, m], [y - 0.28, y + 0.28], color=TEXT, lw=2, zorder=4)
        ax2.text(m, y + 0.36, f"mean {m:.0f}", ha="center", va="bottom", color=TEXT)
    ax2.set_yticks([1, 0])
    ax2.set_yticklabels([r[0] for r in rows])
    ax2.set_ylim(-0.6, 1.75)
    ax2.set_xlabel(f"test questions whose score flipped, of {n_q}")
    ax2.set_title("A batch size change moves a run like a new seed", loc="left", fontsize=11, color=TEXT, pad=10)
    ax2.grid(axis="x", color=GRID, lw=0.8)
    ax2.set_axisbelow(True)

    for ax in (ax1, ax2):
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.tick_params(axis="y", length=0)

    fig.text(0.01, 0.01, "GRPO on Qwen2.5 0.5B Instruct, GSM8K, Tesla T4, plain kernels. Filled dot: the paired test calls the "
             "change significant.", color=TEXT_2, fontsize=8.5)
    fig.subplots_adjust(left=0.07, right=0.98, top=0.88, bottom=0.2, wspace=0.55)
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200, facecolor="white")
    print("saved", out_path)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
