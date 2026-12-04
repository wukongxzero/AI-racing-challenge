"""Robustness bar chart: mean lap time per driver at normal grip vs 30 % less grip (Nathaly).

Run the three evaluations first (MuJoCo car, all drivers, both tracks):
    python -m eval.evaluate --car mujoco
    python -m eval.evaluate --car mujoco --mu-scale 0.7
    python -m eval.evaluate --car mujoco --mu-scale 0.7 --controllers-assume-mu 1.0
then:
    python -m eval.robustness                 # -> results/robustness.png + results/robustness.md

Reads only the saved results/**/*.json, so it takes a second and can be re-run any time.
One panel per track; per driver three bars:
    solid   = mu 1.0 (normal grip)
    lighter = mu 0.7, controller told about the lower grip
    hatched = mu 0.7, controller NOT told (still plans for mu 1.0)
Each bar is labelled with its mean lap time and off-track events; a run that did not finish
all laps is drawn as an empty outline labelled DNF.
"""
from __future__ import annotations

import argparse
import glob
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
import numpy as np  # noqa: E402

from eval.plots import INK, MUTED, _style, color_for  # noqa: E402

CONDITIONS = [  # (label, folder under results/, alpha, hatch)
    ("μ 1.0", "", 1.0, None),
    ("μ 0.7, told", "mu0.7", 0.55, None),
    ("μ 0.7, not told", os.path.join("mu0.7", "assume_mu1"), 0.25, "///"),
]
DRIVER_ORDER = ["Pure Pursuit", "MPCC", "MPCC robust", "MPPI", "PPO"]


def load(folder):
    out = {}
    for f in glob.glob(os.path.join(folder, "*.json")):
        with open(f) as fh:
            d = json.load(fh)
        out[(d["name"], d["track"])] = d["metrics"]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--out", default=None, help="PNG path (default results/robustness.png)")
    args = ap.parse_args()

    data = [load(os.path.join(args.results, sub)) for _, sub, _, _ in CONDITIONS]
    for (label, sub, _, _), d in zip(CONDITIONS, data):
        print(f"{label:16s} {len(d):2d} runs in {os.path.join(args.results, sub) or args.results}")
    if not data[0]:
        raise SystemExit("no results yet - run the eval.evaluate commands in this file's docstring first")

    names = {n for d in data for n, _ in d}
    drivers = [n for n in DRIVER_ORDER if n in names] + sorted(names - set(DRIVER_ORDER))
    tracks = [t for t in ("training", "hidden") if any(t == k[1] for d in data for k in d)]

    fig, axes = plt.subplots(1, len(tracks), figsize=(6.2 * len(tracks), 4.6), sharey=True, squeeze=False)
    width = 0.26
    rows = []
    top = 0.0
    for ax, track in zip(axes[0], tracks):
        _style(ax)
        ax.grid(axis="x", visible=False)
        for i, name in enumerate(drivers):
            color = color_for(name, i)
            for j, ((label, _, alpha, hatch), d) in enumerate(zip(CONDITIONS, data)):
                m = d.get((name, track))
                if m is None:
                    continue
                x = i + (j - 1) * width
                finished = (m.get("completion") or 0) >= 1.0 and m.get("mean_lap")
                v = m["mean_lap"] if finished else (m.get("mean_lap") or 0.0)
                if finished:
                    ax.bar(x, v, width, color=color, alpha=alpha, hatch=hatch,
                           edgecolor="white", linewidth=2)
                    if hatch:   # hatch needs a coloured edge to show; redraw outline only
                        ax.bar(x, v, width, fill=False, hatch=hatch, edgecolor=color, linewidth=0)
                    txt = f"{v:.1f}"
                else:
                    v = max(v, 1.0)
                    ax.bar(x, v, width, fill=False, edgecolor=color, linewidth=1.5, linestyle="--")
                    txt = "DNF"
                off = m.get("off_track_events", 0)
                ax.text(x, v, f"{txt}\n{off} off" if off else txt, ha="center", va="bottom",
                        fontsize=7.5, color=INK if finished else MUTED)
                top = max(top, v)
                rows.append((track, name, label, m.get("mean_lap"), m.get("best_lap"),
                             m.get("laps_completed"), off))
        ax.set_xticks(range(len(drivers)), drivers)
        ax.set_title(f"{track} track", color=INK, pad=4)
    axes[0][0].set_ylim(0, top * 1.3 if top else 1)    # shared y: room for the bar labels
    axes[0][0].set_ylabel("mean lap time (s, lower is better)")
    handles = [Patch(facecolor=MUTED, alpha=a, hatch=h, edgecolor=MUTED if h else "white", label=l)
               for l, _, a, h in CONDITIONS]
    fig.legend(handles=handles, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.0))
    fig.suptitle("Robustness to 30 % less grip (MuJoCo car, 3 laps from standing start)",
                 color=INK, y=1.07)
    fig.tight_layout()
    path = args.out or os.path.join(args.results, "robustness.png")
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)

    md = ["| Track | Driver | Condition | Mean lap (s) | Best lap (s) | Laps | Off-track |",
          "|---|---|---|---|---|---|---|"]
    f2 = lambda v: "–" if v is None else f"{v:.2f}"
    md += [f"| {t} | {n} | {c} | {f2(ml)} | {f2(bl)} | {lc} | {o} |" for t, n, c, ml, bl, lc, o in rows]
    with open(os.path.splitext(path)[0] + ".md", "w", encoding="utf-8") as f:
        f.write("\n".join(md) + "\n")
    print("\n".join(md))
    print(f"\nsaved {path} and {os.path.splitext(path)[0]}.md")


if __name__ == "__main__":
    main()
