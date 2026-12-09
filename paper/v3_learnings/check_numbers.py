"""Independent check of the paper's core numbers (TODO item 4).

    uv run --no-sync python paper/v3_learnings/check_numbers.py [--v2 results/v2]

Recomputes the trained-grid macros of tables/numbers.tex straight from the raw per-run JSONs and the
per-window loss files in results/v2/bigmama/final/, without make_tables.py, runs.csv, summary.csv,
dm_tests.csv or srp26.bench.dm. The DM test is re-implemented here (direct autocovariance sums, no FFT).
Writes check.md next to this file: first line `pass` or `fail: <n> mismatches`, then a table.
"""

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path
from statistics import median

import numpy as np
from scipy import stats

HERE = Path(__file__).parent
UNTRAINED = {"seasonal_naive", "repeat_last"}
DS_ORDER = ["ETTh1", "ETTh2", "ETTm1", "ETTm2", "electricity", "solar", "traffic", "weather"]
DS_NAME = {"ETTh1": "ETTh1", "ETTh2": "ETTh2", "ETTm1": "ETTm1", "ETTm2": "ETTm2", "electricity": "Electricity",
           "solar": "Solar", "traffic": "Traffic", "weather": "Weather"}
SHORT = {"tf_rfft": "rFFTLin", "tf_dct": "DCTLin", "tf_dwt_haar": "HaarLin", "dlinear": "DLinear",
         "tf_stft": "STFTLin", "linear": "Linear", "cyclenet_pro_linear_ci": "CycLinCI",
         "cyclenet_pro_linear": "CycLin", "cyclenet_fixed": "CycFixed", "cyclenet_pro_mlp_ci": "CycMLPCI",
         "cyclenet_pro_mlp": "CycMLP", "cyclenet_pro_sor_ci": "CycSORCI", "cyclenet_pro_sor": "CycSOR",
         "cyclenet_pro_cnn_ci": "CycCNNCI", "cyclenet_pro_cnn": "CycCNN", "patchtst": "PatchTST"}
LABEL = {"tf_rfft": "rFFT-Lin", "cyclenet_fixed": "Cyc-Fixed", "cyclenet_pro_mlp_ci": "Cyc-MLP-CI",
         "patchtst": "PatchTST", "cyclenet_pro_linear_ci": "Cyc-Lin-CI", "tf_dct": "DCT-Lin"}
PAIRS = [("tf_rfft", "linear", 0), ("tf_dct", "linear", 0), ("tf_dwt_haar", "linear", 0), ("dlinear", "linear", 0),
         ("tf_stft", "linear", 0), ("cyclenet_pro_linear_ci", "linear", 0), ("cyclenet_fixed", "linear", 0),
         ("cyclenet_pro_mlp_ci", "cyclenet_pro_linear_ci", 0), ("cyclenet_pro_sor_ci", "cyclenet_pro_linear_ci", 0),
         ("cyclenet_pro_cnn_ci", "cyclenet_pro_linear_ci", 0), ("cyclenet_pro_linear_ci", "cyclenet_pro_linear", 1),
         ("cyclenet_pro_mlp_ci", "cyclenet_pro_mlp", 1), ("cyclenet_pro_sor_ci", "cyclenet_pro_sor", 1),
         ("cyclenet_pro_cnn_ci", "cyclenet_pro_cnn", 1), ("patchtst", "cyclenet_pro_mlp_ci", 0),
         ("patchtst", "cyclenet_fixed", 0)]
EXTRA_DM_PAIRS = [("cyclenet_fixed", "cyclenet_pro_linear_ci", 0)]  # tested, not in the paired table


# ----------------------------------------------------------------------------- statistics
def acov(d, lag):
    x = d - d.mean()
    n = len(x)
    return [float(x @ x) / n] + [float(x[k:] @ x[:-k]) / n for k in range(1, min(lag, n - 1) + 1)]


def dm(la, lb, h):
    """(stat, p, kernel). HLN-corrected DM, t(n-1), rectangular LRV at lag h-1, Bartlett bandwidth 2h fallback."""
    d = la - lb
    n = len(d)
    g = acov(d, h - 1)
    v, kern = g[0] + 2 * sum(g[1:]), "rect"
    if not v > 0:
        g = acov(d, 2 * h)
        L = len(g) - 1
        v, kern = g[0] + 2 * sum((1 - k / (L + 1)) * g[k] for k in range(1, L + 1)), "bartlett"
    if not v > 0:
        return 0.0, 1.0, "none"
    s = d.mean() / np.sqrt(v / n)
    k = (n + 1 - 2 * h + h * (h - 1) / n) / n
    if k > 0:
        s *= np.sqrt(k)
    return float(s), float(2 * stats.t.sf(abs(s), n - 1)), kern


def holm(ps):
    m = len(ps)
    out, run = [0.0] * m, 0.0
    for rank, i in enumerate(sorted(range(m), key=lambda i: ps[i])):
        run = max(run, min(1.0, (m - rank) * ps[i]))
        out[i] = run
    return out


def sig_counts(sub):
    adj = holm([t["p"] for t in sub])
    return (sum(q < 0.05 and t["s"] < 0 for q, t in zip(adj, sub)),
            sum(q < 0.05 and t["s"] > 0 for q, t in zip(adj, sub)), adj)


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--v2", default="results/v2")
    a = ap.parse_args()
    final = Path(a.v2) / "bigmama" / "final"

    runs = []  # (ds, H, model, seed, mse)
    losses = defaultdict(list)
    for f in sorted(final.glob("*/H*/*/s*.json")):
        j = json.loads(f.read_text())
        key = (j["dataset"], j["pred_len"], j["model"])
        runs.append((*key, j["seed"], j["metrics"]["mse"]))
        w = f.parent / (f.stem + ".wmse.npy")
        if w.exists():
            losses[key].append(np.load(w).astype(np.float64))

    per = defaultdict(list)
    for d, h, m, sd, mse in runs:
        per[(d, h, m)].append(mse)
    mean = {k: float(np.mean(v)) for k, v in per.items()}
    std = {k: float(np.std(v, ddof=1)) for k, v in per.items() if len(v) > 1}
    cells = sorted({(d, h) for d, h, _ in mean}, key=lambda c: (DS_ORDER.index(c[0]), c[1]))
    models = sorted({m for _, _, m in mean})
    trained = [m for m in models if m not in UNTRAINED]
    got = {"nRuns": str(len(runs)), "nModels": str(len(models)), "nTrained": str(len(trained)),
           "nTrainedRuns": str(sum(r[2] in trained for r in runs)), "nCells": str(len(cells))}

    # winners, gaps, ranks
    winners, g2, g5, w3, ranks, tied = [], [], [], [], defaultdict(list), []
    for c in cells:
        vals = sorted((mean[(*c, m)], m) for m in trained)
        best = vals[0][0]
        winners.append(vals[0][1])
        if vals[1][0] == best:  # identical runs; the name that sorts first gets the win (as in make_tables)
            tied.append(f"{c[0]} H={c[1]}: " + ", ".join(m for v, m in vals if v == best))
        g2.append(vals[1][0] / best - 1)
        g5.append(vals[4][0] / best - 1)
        w3.append(sum(v <= best * 1.03 for v, _ in vals))
        for r, (_, m) in zip(stats.rankdata([v for v, _ in vals]), vals):  # ties share the average rank
            ranks[m].append(float(r))
    wc = defaultdict(int)
    for w in winners:
        wc[w] += 1
    for m, n in (("patchtst", "PatchTST"), ("cyclenet_fixed", "CycFixed"), ("cyclenet_pro_mlp_ci", "CycMLPCI"),
                 ("cyclenet_pro_linear_ci", "CycLinCI"), ("tf_dct", "DCT"), ("tf_rfft", "rFFT")):
        got["wins" + n] = str(wc[m])
    got["winsTF"] = str(sum(v for k, v in wc.items() if k.startswith("tf_")))
    got["nDistinctWinners"] = str(len(wc))
    got["medGapSecond"] = f"{median(g2) * 100:.1f}"
    got["medGapFifth"] = f"{median(g5) * 100:.1f}"
    got["medWithinThree"] = f"{median(w3):.1f}"
    for m in ("patchtst", "cyclenet_fixed", "cyclenet_pro_mlp_ci", "cyclenet_pro_linear_ci", "tf_rfft", "linear",
              "dlinear", "cyclenet_pro_cnn_ci", "tf_stft"):
        got["rank" + SHORT[m]] = f"{np.mean(ranks[m]):.1f}"

    # seed variability
    cvs = [std[k] / mean[k] for k in std if len(per[k]) == 3]
    got["medSeedCV"] = f"{median(cvs) * 100:.2f}"
    got["nUnstable"] = str(sum(cv > 0.05 for cv in cvs))
    got["nSeedCells"] = str(len(cvs))
    flips = []
    for sd in sorted({r[3] for r in runs if r[2] in trained}):
        one = {(d, h, m): x for d, h, m, s, x in runs if s == sd and m in trained}
        flips.append(sum(min((one[(*c, m)], m) for m in trained if (*c, m) in one)[1] != w
                         for c, w in zip(cells, winners)))
    got["singleSeedFlipMin"], got["singleSeedFlipMax"] = str(min(flips)), str(max(flips))

    fam = ["linear", "dlinear", "tf_rfft", "tf_dct", "tf_dwt_haar", "tf_dwt_db4"]
    spread = {c: (max(mean[(*c, m)] for m in fam) / min(mean[(*c, m)] for m in fam) - 1) * 100 for c in cells}
    got["linFamSpreadMed"] = f"{median(spread.values()):.1f}"
    got["linFamSpreadBigData"] = f"{max(v for c, v in spread.items() if c[0] in ('electricity', 'solar', 'traffic')):.1f}"

    # single values quoted in the text
    got["dlinearEtthTwoSevenTwenty"] = f"{mean[('ETTh2', 720, 'dlinear')]:.4f}"
    got["cycLinEtthTwoSevenTwenty"] = f"{mean[('ETTh2', 720, 'cyclenet_pro_linear')]:.4f}"
    got["rfftEtthTwoSevenTwenty"] = f"{mean[('ETTh2', 720, 'tf_rfft')]:.4f}"
    got["trafficSevenTwentyCycLin"] = f"{mean[('traffic', 720, 'cyclenet_pro_linear')]:.4f}"
    got["trafficSevenTwentyCycLinStd"] = f"{std[('traffic', 720, 'cyclenet_pro_linear')]:.4f}"
    for m, n in (("cyclenet_fixed", "elecCycFixed"), ("cyclenet_pro_linear_ci", "elecCycLinCI")):
        got[n] = f"{np.mean([mean[('electricity', h, m)] for h in (96, 192, 336, 720)]):.4f}"

    # per-window losses: seed-averaged mean must equal the JSON MSE
    sl = {k: np.mean(v, axis=0) for k, v in losses.items()}
    worst = max(abs(sl[k].mean() - mean[k]) / mean[k] for k in sl)
    loss_ok = worst < 1e-5 and len(sl) == len(mean)

    # DM tests
    tests = []
    for d, h in cells:
        for A, B, no1 in PAIRS + EXTRA_DM_PAIRS:
            if not (no1 and d == "ETTh1"):
                s, p, kern = dm(sl[(d, h, A)], sl[(d, h, B)], h)
                tests.append(dict(kind="cmp", d=d, h=h, A=A, B=B, s=s, p=p, kern=kern))
        tr = {m: sl[(d, h, m)] for m in trained}
        best = min(tr, key=lambda m: tr[m].mean())
        for m in tr:
            if m != best:
                s, p, kern = dm(tr[best], tr[m], h)
                tests.append(dict(kind="best", d=d, h=h, A=best, B=m, s=s, p=p, kern=kern,
                                  same=bool(np.array_equal(tr[best], tr[m])), mB=tr[m].mean()))
    got["nDMTests"] = str(len(tests))
    got["nDMBartlett"] = str(sum(t["kern"] == "bartlett" for t in tests))
    got["nDMIdentical"] = str(sum(t["kern"] == "none" for t in tests))

    for A, B, no1 in PAIRS:
        dl = [mean[(*c, A)] / mean[(*c, B)] - 1 for c in cells if not (no1 and c[0] == "ETTh1")]
        key = "cmp" + SHORT[A] + "vs" + SHORT[B]
        got[key] = f"{median(dl) * 100:+.2f}"
        got[key + "wins"] = f"{sum(x < 0 for x in dl)}/{len(dl)}"
        nA, nB, _ = sig_counts([t for t in tests if t["kind"] == "cmp" and t["A"] == A and t["B"] == B])
        got[key + "dmA"], got[key + "dmB"] = str(nA), str(nB)

    sub = [t for t in tests if t["kind"] == "cmp" and t["A"] == "cyclenet_pro_linear_ci" and t["B"] == "linear"]
    _, _, adj = sig_counts(sub)
    better = {t["d"] for q, t in zip(adj, sub) if q < 0.05 and t["s"] < 0}
    got["dmCycBetterCells"] = ", ".join(DS_NAME[d] for d in DS_ORDER if d in better)
    worse = sorted(((t["d"], t["h"]) for q, t in zip(adj, sub) if q < 0.05 and t["s"] > 0),
                   key=lambda x: (DS_ORDER.index(x[0]), x[1]))
    got["dmCycWorseCells"] = ", ".join(f"{DS_NAME[d]} $H{{=}}{h}$" for d, h in worse)

    sub = [t for t in tests if t["kind"] == "cmp" and t["A"] == "cyclenet_fixed"
           and t["B"] == "cyclenet_pro_linear_ci" and t["d"] == "electricity"]
    got["dmElecFixedBetter"], got["dmElecCells"] = str(sig_counts(sub)[0]), str(len(sub))

    win_cells, ties = [], []
    for c in cells:
        sub = [t for t in tests if t["kind"] == "best" and (t["d"], t["h"]) == c and not t["same"]]
        _, _, adj = sig_counts(sub)
        i = min(range(len(sub)), key=lambda i: sub[i]["mB"])
        if adj[i] < 0.05 and sub[i]["s"] < 0:
            win_cells.append(f"{DS_NAME[c[0]]} $H{{=}}{c[1]}$ ({LABEL.get(sub[i]['A'], sub[i]['A'])})")
        ties.append(1 + sum(q >= 0.05 for q in adj))
    got["dmWinnerSig"] = str(len(win_cells))
    got["dmWinnerCells"] = ", ".join(win_cells)
    got["dmTieMed"] = f"{median(ties):g}"
    got["dmTieMax"] = str(max(ties))
    got["dmTieOne"] = str(sum(t == 1 for t in ties))

    # compare with the paper
    paper = dict(re.findall(r"\\newcommand\{\\(\w+)\}\{(.*)\}", (HERE / "tables/numbers.tex").read_text()))
    rows, bad = [], 0
    for k in sorted(got):
        exp = paper.get(k, "(missing)")
        ok = exp == got[k]
        bad += not ok
        rows.append(f"| `{k}` | {exp} | {got[k]} | {'ok' if ok else '**MISMATCH**'} |")
    status = "pass" if bad == 0 and loss_ok else f"fail: {bad} mismatches" + ("" if loss_ok else ", loss files")
    out = [status, "", "# check.md - independent recomputation of the paper's trained-grid numbers", "",
           f"Source: {len(runs)} run JSONs and their `.wmse.npy` files under `{final.as_posix()}`. "
           "Script: `paper/v3_learnings/check_numbers.py` (own DM test and Holm; reads no CSV, no make_tables).", "",
           f"Per-window loss means vs JSON MSE: largest relative difference {worst:.1e} ({'ok' if loss_ok else 'FAIL'}).",
           "Winner cells that are exact ties between identical models (the win is credited to the name that "
           "sorts first, in both scripts): " + ("; ".join(tied) or "none") + ".",
           f"Macros checked: {len(got)} of {len(paper)} in `tables/numbers.tex`. Not covered here: foundation, "
           "fine-tuning, stride-1, DSOF, decomposition, band-share, cross-machine and DM-size macros.", "",
           "| macro | numbers.tex | recomputed | |", "|---|---|---|---|", *rows]
    (HERE / "check.md").write_text("\n".join(out) + "\n", encoding="utf-8")
    print(status)
    for r in rows:
        if "MISMATCH" in r:
            print(r)


if __name__ == "__main__":
    main()
