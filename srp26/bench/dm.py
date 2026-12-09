"""Diebold--Mariano tests on the stored per-window test losses (protocol: claimed winners need DM tests).

    uv run python -m srp26.bench.dm --set bigmama [--results-root D:/uni/SRP26/results/v2]
    uv run python -m srp26.bench.dm --simulate     # size check of the test -> results/v2/dm_size_simulation.csv

Every final run saves its stride-1 per-window test MSE as ``s<seed>.wmse.npy``. For a comparison of
model A against model B in one (dataset, horizon) cell we

1. average the per-window MSE over the available seeds of each model (so the mean of the loss series
   equals the seed-mean MSE reported in the tables),
2. form the loss differential d_t = L_A,t - L_B,t over the test windows t = 1..n,
3. compute the DM statistic with the rectangular-kernel long-run variance at lag H-1 (stride-1 windows
   of length H overlap, so d_t is serially dependent at least up to lag H-1); see ``dm_test``,
4. apply the Harvey--Leybourne--Newbold (1997) small-sample factor with h = H and compare to a
   Student t distribution with n-1 degrees of freedom (two-sided p-value).

Negative statistic = A has lower loss. Results go to ``results/v2/<set>/dm_tests.csv``:
* ``kind=comparison``: the paired comparisons of the paper (``COMPARISONS``), every cell;
* ``kind=vs_best``: in every cell, the best trained model (lowest seed-mean MSE) against each other
  trained model. A model whose difference to the best is not significant is statistically tied with it.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from srp26.bench.env import REPO_ROOT

UNTRAINED = ("seasonal_naive", "repeat_last")

# (A, B, exclude ETTh1). Same pairs as tab_paired in paper/v3_learnings/make_tables.py.
COMPARISONS = [
    ("tf_rfft", "linear", False), ("tf_dct", "linear", False), ("tf_dwt_haar", "linear", False),
    ("dlinear", "linear", False), ("tf_stft", "linear", False),
    ("cyclenet_pro_linear_ci", "linear", False), ("cyclenet_fixed", "linear", False),
    ("cyclenet_pro_mlp_ci", "cyclenet_pro_linear_ci", False), ("cyclenet_pro_sor_ci", "cyclenet_pro_linear_ci", False),
    ("cyclenet_pro_cnn_ci", "cyclenet_pro_linear_ci", False),
    ("cyclenet_pro_linear_ci", "cyclenet_pro_linear", True), ("cyclenet_pro_mlp_ci", "cyclenet_pro_mlp", True),
    ("cyclenet_pro_sor_ci", "cyclenet_pro_sor", True), ("cyclenet_pro_cnn_ci", "cyclenet_pro_cnn", True),
    ("patchtst", "cyclenet_pro_mlp_ci", False), ("patchtst", "cyclenet_fixed", False),
    ("cyclenet_fixed", "cyclenet_pro_linear_ci", False),
]


def newey_west_var(d: np.ndarray, lag: int) -> float:
    """Long-run variance of d (Bartlett kernel, bandwidth ``lag``), autocovariances via FFT."""
    n = len(d)
    x = d - d.mean()
    lag = int(min(max(lag, 0), n - 1))
    f = np.fft.rfft(x, 2 * n)
    acov = np.fft.irfft(f * np.conj(f))[: lag + 1] / n  # gamma_0 .. gamma_lag
    w = 1.0 - np.arange(1, lag + 1) / (lag + 1.0)
    return float(acov[0] + 2.0 * np.sum(w * acov[1:]))


def rectangular_var(d: np.ndarray, lag: int) -> float:
    """Long-run variance with the truncated (rectangular) kernel: gamma_0 + 2 * sum_{k<=lag} gamma_k."""
    n = len(d)
    x = d - d.mean()
    lag = int(min(max(lag, 0), n - 1))
    f = np.fft.rfft(x, 2 * n)
    acov = np.fft.irfft(f * np.conj(f))[: lag + 1] / n
    return float(acov[0] + 2.0 * acov[1:].sum())


def dm_test(loss_a: np.ndarray, loss_b: np.ndarray, h: int) -> dict:
    """DM test of equal predictive accuracy; HLN-corrected, t(n-1) reference, two-sided.

    Long-run variance: rectangular kernel with lag h-1 (Diebold & Mariano 1995, Harvey et al. 1997). In
    simulations with stride-1 overlapping windows this held the 5% size best (3-7%), while Bartlett with
    bandwidth h-1 over-rejected (9-13%). If the rectangular estimate is not positive, Newey--West with
    bandwidth 2h is used instead (``var_kernel`` records which).
    """
    d = np.asarray(loss_a, dtype=np.float64) - np.asarray(loss_b, dtype=np.float64)
    n = len(d)
    mean = float(d.mean())
    var, kernel = rectangular_var(d, h - 1), "rect"
    if not var > 0:
        var, kernel = newey_west_var(d, 2 * h), "bartlett"
    if n < 2 or var <= 0 or not np.isfinite(var):
        # identical forecasts (e.g. a -CI variant equal to its twin) or a degenerate series
        return {"n": n, "mean_diff": mean, "dm_stat": 0.0, "p_value": 1.0, "var_kernel": "none"}
    dm = mean / np.sqrt(var / n)
    k = (n + 1 - 2 * h + h * (h - 1) / n) / n
    if k > 0:
        dm *= np.sqrt(k)
    p = float(2 * stats.t.sf(abs(dm), df=n - 1))
    return {"n": n, "mean_diff": mean, "dm_stat": float(dm), "p_value": p, "var_kernel": kernel}


def holm(p: pd.Series) -> pd.Series:
    """Holm step-down adjusted p-values (family = the given series)."""
    p = pd.Series(p, dtype=float)
    order = p.sort_values().index
    m = len(p)
    adj, run = pd.Series(index=p.index, dtype=float), 0.0
    for i, k in enumerate(order):
        run = max(run, min(1.0, (m - i) * p[k]))
        adj[k] = run
    return adj


def seed_mean_losses(cell_dir: Path) -> dict:
    """{model: per-window MSE averaged over seeds} for one dataset/H directory."""
    out = {}
    for mdir in sorted(p for p in cell_dir.iterdir() if p.is_dir()):
        arrs = [np.load(f).astype(np.float64) for f in sorted(mdir.glob("s*.wmse.npy"))]
        if not arrs:
            continue
        if len({len(a) for a in arrs}) != 1:
            raise ValueError(f"{mdir}: seeds have different window counts")
        out[mdir.name] = np.mean(arrs, axis=0)
    return out


def run(final_dir: Path) -> pd.DataFrame:
    rows = []
    for ddir in sorted(p for p in final_dir.iterdir() if p.is_dir()):
        for hdir in sorted(p for p in ddir.iterdir() if p.is_dir() and p.name.startswith("H")):
            h = int(hdir.name[1:])
            L = seed_mean_losses(hdir)
            base = {"dataset": ddir.name, "pred_len": h}
            for a, b, no_etth1 in COMPARISONS:
                if (no_etth1 and ddir.name == "ETTh1") or a not in L or b not in L:
                    continue
                r = dm_test(L[a], L[b], h)
                rows.append({**base, "kind": "comparison", "A": a, "B": b,
                             "mse_A": L[a].mean(), "mse_B": L[b].mean(), **r})
            trained = {m: v for m, v in L.items() if m not in UNTRAINED}
            best = min(trained, key=lambda m: trained[m].mean())
            for m, v in trained.items():
                if m == best:
                    continue
                r = dm_test(trained[best], v, h)
                rows.append({**base, "kind": "vs_best", "A": best, "B": m,
                             "mse_A": trained[best].mean(), "mse_B": v.mean(), **r})
            print(f"{ddir.name} H{h}: {len(trained)} trained models, best {best}")
    return pd.DataFrame(rows)


# fine-tuned variant -> its zero-shot base (foundation_s1 result name)
FT_BASE = {"chronos_t5_lora": "chronos_t5", "chronos_t5_lora_fourier": "chronos_t5_fourier",
           "chronos_bolt_lora": "chronos_bolt", "chronos_bolt_lora_fourier": "chronos_bolt_fourier",
           "ttm_ft": "ttm", "ttm_r2_ft": "ttm_r2"}
DECOUPLE_SUFFIXES = ("_fourier", "_trendfourier")


def run_foundation(set_root: Path) -> pd.DataFrame:
    """DM tests for zero-shot (``foundation_s1``) and fine-tuned (``finetune``) runs on stride-1 windows.

    Per cell, every foundation / fine-tuned flavour is tested against Linear and against the best
    trained model; decoupled flavours against their raw model; fine-tuned variants against their
    zero-shot base. Only results that cover all stride-1 test windows of the cell are used.
    Names: ``fm:<result name>`` and ``ft:<variant>``.
    """
    rows = []
    final = set_root / "final"
    for ddir in sorted(p for p in final.iterdir() if p.is_dir()):
        for hdir in sorted(p for p in ddir.iterdir() if p.is_dir() and p.name.startswith("H")):
            h = int(hdir.name[1:])
            trained = {m: v for m, v in seed_mean_losses(hdir).items() if m not in UNTRAINED}
            if not trained:
                continue
            n = len(next(iter(trained.values())))
            other = {}
            for sub, tag in (("foundation_s1", "fm"), ("finetune", "ft")):
                cdir = set_root / sub / ddir.name / hdir.name
                if cdir.is_dir():
                    for m, v in _seed_mean_losses_lenient(cdir).items():
                        if len(v) == n:
                            other[f"{tag}:{m}"] = v
            if not other:
                continue
            best = min(trained, key=lambda m: trained[m].mean())
            base = {"dataset": ddir.name, "pred_len": h}
            pairs = []
            for m in other:
                pairs += [(m, "linear", "fm_vs_linear"), (m, best, "fm_vs_best")]
                name = m.split(":", 1)[1]
                if m.startswith("fm:"):
                    for suf in DECOUPLE_SUFFIXES:
                        if name.endswith(suf) and f"fm:{name[:-len(suf)]}" in other:
                            pairs.append((m, f"fm:{name[:-len(suf)]}", "decouple_vs_raw"))
                elif FT_BASE.get(name) and f"fm:{FT_BASE[name]}" in other:
                    pairs.append((m, f"fm:{FT_BASE[name]}", "finetune_vs_zeroshot"))
            L = {**trained, **other}
            for a, b, kind in pairs:
                if b not in L:
                    continue
                r = dm_test(L[a], L[b], h)
                rows.append({**base, "kind": kind, "A": a, "B": b, "mse_A": L[a].mean(), "mse_B": L[b].mean(), **r})
            print(f"{ddir.name} H{h}: {len(other)} foundation/fine-tuned flavours")
    return pd.DataFrame(rows)


def _seed_mean_losses_lenient(cell_dir: Path) -> dict:
    """Like seed_mean_losses, but skips a flavour whose seeds disagree in window count."""
    out = {}
    for mdir in sorted(p for p in cell_dir.iterdir() if p.is_dir()):
        arrs = [np.load(f).astype(np.float64) for f in sorted(mdir.glob("s*.wmse.npy"))]
        if arrs and len({len(a) for a in arrs}) == 1:
            out[mdir.name] = np.mean(arrs, axis=0)
    return out


def _window_losses(e: np.ndarray, h: int) -> np.ndarray:
    c = np.concatenate([[0.0], np.cumsum(e ** 2)])
    return (c[h:] - c[:-h]) / h


def simulate_size(sims: int = 300, seed: int = 0) -> pd.DataFrame:
    """Rejection rate at 5% under equal accuracy, stride-1 overlapping windows, for two kernels.

    Per-step errors are i.i.d. N(0,1) (rho=0) or AR(1) with persistence rho; both models share the
    distribution, so the null holds. Settings mimic ETT cells (n = 2000-2785 windows).
    """
    rng = np.random.default_rng(seed)
    rows = []
    for h, n, rho in [(24, 2000, 0.0), (96, 2785, 0.0), (24, 2000, 0.9), (96, 2785, 0.95)]:
        rej = {"rect": 0, "bartlett": 0}
        for _ in range(sims):
            def series():
                z = rng.normal(size=n + h - 1)
                if rho:
                    a = np.empty_like(z)
                    a[0] = z[0]
                    for i in range(1, len(z)):
                        a[i] = rho * a[i - 1] + np.sqrt(1 - rho ** 2) * z[i]
                    z = a
                return _window_losses(z, h)
            d = series() - series()
            k = np.sqrt((n + 1 - 2 * h + h * (h - 1) / n) / n)
            for name, var in (("rect", rectangular_var(d, h - 1)), ("bartlett", newey_west_var(d, h - 1))):
                s = d.mean() / np.sqrt(var / n) * k
                rej[name] += 2 * stats.t.sf(abs(s), df=n - 1) < 0.05
        rows += [{"H": h, "n": n, "rho": rho, "kernel": kname, "sims": sims, "reject_rate": v / sims}
                 for kname, v in rej.items()]
        print(rows[-2:])
    return pd.DataFrame(rows)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--simulate", action="store_true",
                   help="Only run the size simulation -> results/v2/dm_size_simulation.csv")
    p.add_argument("--set", default="bigmama")
    p.add_argument("--results-root", default=str(REPO_ROOT / "results" / "v2"),
                   help="Folder holding <set>/final/**/s*.wmse.npy (the .npy files are not in git).")
    p.add_argument("--out", help="Output CSV (default: results/v2/<set>/dm_tests.csv in this checkout).")
    p.add_argument("--foundation", action="store_true",
                   help="Test foundation_s1 + finetune flavours -> results/v2/<set>/dm_tests_foundation.csv")
    a = p.parse_args()
    if a.foundation:
        df = run_foundation(Path(a.results_root) / a.set)
        out = Path(a.out) if a.out else REPO_ROOT / "results" / "v2" / a.set / "dm_tests_foundation.csv"
        df.to_csv(out, index=False)
        print(f"{len(df)} tests -> {out}")
        return
    if a.simulate:
        out = REPO_ROOT / "results" / "v2" / "dm_size_simulation.csv"
        simulate_size().to_csv(out, index=False)
        print(f"-> {out}")
        return
    df = run(Path(a.results_root) / a.set / "final")
    out = Path(a.out) if a.out else REPO_ROOT / "results" / "v2" / a.set / "dm_tests.csv"
    df.to_csv(out, index=False)
    print(f"{len(df)} tests -> {out}")


if __name__ == "__main__":
    main()
