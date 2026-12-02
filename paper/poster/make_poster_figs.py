"""Poster figures for the SRP26 A3 poster. All values come from results/v2 (same sources as
paper/v3_learnings/make_tables.py).

    uv run python paper/poster/make_poster_figs.py --v2 results/v2
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from srp26.bench.dm import holm  # noqa: E402

DS_ORDER = ["ETTh1", "ETTh2", "ETTm1", "ETTm2", "electricity", "solar", "traffic", "weather"]
DS_NAME = {"ETTh1": "ETTh1", "ETTh2": "ETTh2", "ETTm1": "ETTm1", "ETTm2": "ETTm2",
           "electricity": "Electricity", "solar": "Solar", "traffic": "Traffic", "weather": "Weather"}
BANDS = ["level_mse", "slow_mse", "daily_mse", "fast_mse"]
BAND_LABEL = ["level", "slow (>36 h)", "daily (8–36 h)", "fast (<8 h)"]
BAND_COL = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]  # validated (dataviz validator, light)
BAND_INK = ["#ffffff", "#ffffff", "#0b0b0b", "#0b0b0b"]
INK, INK2, MUTED, GRID, AXIS = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
GOOD, BAD = "#2a78d6", "#e34948"

from matplotlib import font_manager  # noqa: E402

for _f in Path("D:/tools/MiKTeX/fonts/opentype/public/fira").glob("FiraSans-*.otf"):
    font_manager.fontManager.addfont(str(_f))

plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Fira Sans", "DejaVu Sans"],
    "font.size": 13, "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "xtick.color": INK2,
    "ytick.color": INK, "ytick.labelsize": 13, "xtick.labelsize": 13, "axes.spines.top": False, "axes.spines.right": False,
    "pdf.fonttype": 42, "savefig.transparent": True,
})


def clean(ax, grid_axis="x"):
    ax.grid(axis=grid_axis, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)


def fig_ties(dm, out, size=(4.3, 2.75), sfx=""):
    """E1: number of models statistically tied with the best, per cell."""
    dmb = dm[dm.kind == "vs_best"]
    ties = []
    for (_, _), g in dmb.groupby(["dataset", "pred_len"]):
        g = g[g.mean_diff != 0]
        adj = holm(g.p_value)
        ties.append(1 + int((adj >= 0.05).sum()))
    ties = np.array(ties)
    vals, counts = np.unique(ties, return_counts=True)
    fig, ax = plt.subplots(figsize=size)
    x = np.arange(1, ties.max() + 1)
    c = np.array([counts[vals == v].sum() if v in vals else 0 for v in x])
    ax.bar(x, c, color=[BAD if v == 1 else GOOD for v in x], width=0.75)
    for xi, ci in zip(x, c):
        if ci:
            ax.text(xi, ci + 0.1, str(ci), ha="center", va="bottom", color=INK, fontsize=plt.rcParams["font.size"] - 1)
    ax.set_xticks(x)
    ax.set_ylim(0, c.max() + 1)
    ax.set_xlabel("models tied with the best (incl. best)")
    ax.set_ylabel("cells (of %d)" % len(ties))
    clean(ax, "y")
    fig.tight_layout()
    fig.savefig(out / f"fig_ties{sfx}.pdf")
    plt.close(fig)
    return ties


def fig_bands(r, out, size=(6.3, 2.75), sfx=""):
    """E4: share of MSE per physical band for Cyc-Lin-CI, averaged over horizons."""
    m = r.groupby(["dataset", "pred_len", "model"])[BANDS + ["mse"]].mean()
    m[BANDS] = m[BANDS].fillna(0.0)  # band without a frequency bin at this horizon holds no error
    ref = m.xs("cyclenet_pro_linear_ci", level=2)
    share = ref[BANDS].div(ref.mse, axis=0).groupby(level=0).mean() * 100
    order = share.loc[DS_ORDER].sort_values("daily_mse").index.tolist()
    fig, ax = plt.subplots(figsize=size)
    for i, d in enumerate(order):
        left = 0
        for b, col, ink in zip(BANDS, BAND_COL, BAND_INK):
            w = share.loc[d, b]
            ax.barh(i, w, left=left, color=col, height=0.7, edgecolor="#fcfcfb", linewidth=2)
            if w >= 8:
                ax.text(left + w / 2, i, f"{w:.0f}", ha="center", va="center", color=ink, fontsize=plt.rcParams["font.size"] - 1)
            left += w
    ax.set_yticks(range(len(order)), [DS_NAME[d] for d in order])
    ax.set_xlim(0, 100)
    ax.set_xlabel("share of test MSE (%)")
    ax.legend([plt.Rectangle((0, 0), 1, 1, color=c) for c in BAND_COL], BAND_LABEL, ncol=4,
              loc="lower center", bbox_to_anchor=(0.42, 1.0), frameon=False, fontsize=plt.rcParams["font.size"],
              handlelength=0.9, handletextpad=0.4, columnspacing=0.9)
    clean(ax, "x")
    fig.tight_layout()
    fig.savefig(out / f"fig_bands{sfx}.pdf")
    plt.close(fig)


def fig_cycle(s, out, size=(4.3, 2.75), sfx=""):
    """E3: change in MSE from adding the cycle term (Cyc-Lin-CI vs Linear), per dataset."""
    P = s.pivot_table(index=["dataset", "pred_len"], columns="model", values="mse_mean")
    eff = ((P["cyclenet_pro_linear_ci"] / P["linear"] - 1) * 100).groupby(level=0)
    mean, lo, hi = eff.mean(), eff.min(), eff.max()
    order = mean.loc[DS_ORDER].sort_values().index.tolist()
    fig, ax = plt.subplots(figsize=size)
    for i, d in enumerate(order):
        v = round(mean.loc[d], 1) + 0.0
        ax.barh(i, v, color=GOOD if v < 0 else BAD, height=0.62)
        ax.errorbar(v, i, xerr=[[v - lo.loc[d]], [hi.loc[d] - v]], fmt="none", ecolor=INK2, elinewidth=1.2,
                    capsize=3)
        end = hi.loc[d] if v >= 0 else lo.loc[d]
        ax.text(end + (0.3 if v >= 0 else -0.3), i, f"{v:+.1f}%" if v else "0.0%",
                ha="left" if v >= 0 else "right", va="center", fontsize=plt.rcParams["font.size"] - 1, color=INK)
    ax.set_xlim(lo.min() - 4.2, hi.max() + 3.6)
    ax.axvline(0, color=AXIS, lw=1)
    ax.set_yticks(range(len(order)), [DS_NAME[d] for d in order])
    ax.set_xlabel("MSE change (%)   ← better | worse →")
    clean(ax, "x")
    fig.tight_layout()
    fig.savefig(out / f"fig_cycle{sfx}.pdf")
    plt.close(fig)


def fig_foundation(f, out, size=(6.3, 2.75), sfx=""):
    """E7: zero-shot foundation models relative to a trained Linear model (stride-H windows)."""
    fm = f.groupby(["dataset", "pred_len", "model"]).mse.mean().unstack("model")
    models = [("timesfm", "TimesFM-2.5", "#2a78d6"), ("chronos_bolt", "Chronos-Bolt", "#eb6834"),
              ("chronos_t5", "Chronos-T5", "#1baf7a")]
    rel = {k: ((fm[k] / fm["linear"] - 1) * 100).groupby(level=0).mean() for k, _, _ in models}
    order = DS_ORDER
    fig, ax = plt.subplots(figsize=size)
    offs = [-0.22, 0, 0.22]
    for (k, name, col), o in zip(models, offs):
        y = np.arange(len(order)) + o
        ax.scatter(rel[k].loc[order].values, y, s=70, color=col, label=name, zorder=3,
                   edgecolor="#fcfcfb", linewidth=1.5)
    ax.axvline(0, color=INK2, lw=1.2)
    ax.set_yticks(range(len(order)), [DS_NAME[d] for d in order])
    ax.invert_yaxis()
    ax.set_xlabel("MSE vs. trained Linear (%)   ← better | worse →")
    ax.legend(frameon=False, fontsize=plt.rcParams["font.size"], loc="lower center", bbox_to_anchor=(0.42, 1.0), ncol=3,
              handletextpad=0.2, columnspacing=1.0)
    clean(ax, "x")
    fig.tight_layout()
    fig.savefig(out / f"fig_foundation{sfx}.pdf")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--v2", default="results/v2")
    ap.add_argument("--out", default=str(Path(__file__).parent / "figures"))
    a = ap.parse_args()
    v2, out = Path(a.v2), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    s = pd.read_csv(v2 / "bigmama/summary.csv")
    r = pd.read_csv(v2 / "bigmama/runs.csv")
    dm = pd.read_csv(v2 / "bigmama/dm_tests.csv")
    f = pd.read_csv(v2 / "bigmama/foundation_vs_trained_bigmama.csv")
    ties = fig_ties(dm, out)
    fig_bands(r, out)
    fig_cycle(s, out)
    fig_foundation(f, out)
    # slide versions (16:9 beamer, 16 cm wide): drawn at their slide size so text prints at ~10 pt
    with plt.rc_context({"font.size": 10, "xtick.labelsize": 10, "ytick.labelsize": 10}):
        fig_ties(dm, out, size=(3.3, 2.3), sfx="_slide")
        fig_bands(r, out, size=(5.6, 2.35), sfx="_slide")
        fig_cycle(s, out, size=(3.3, 2.4), sfx="_slide")
        fig_foundation(f, out, size=(3.9, 2.5), sfx="_slide")
    print("ties per cell:", sorted(ties.tolist()))


if __name__ == "__main__":
    main()
