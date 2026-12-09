"""Tests for the Diebold--Mariano module (srp26/bench/dm.py)."""

import numpy as np
import pandas as pd

from srp26.bench.dm import dm_test, holm, newey_west_var, rectangular_var


def _window_losses(e, H):
    """Per-window MSE of stride-1 windows of length H over a per-step squared-error series."""
    c = np.concatenate([[0.0], np.cumsum(e ** 2)])
    return (c[H:] - c[:-H]) / H


def test_identical_forecasts_give_p_one():
    x = np.random.default_rng(0).random(500)
    r = dm_test(x, x.copy(), 96)
    assert r["p_value"] == 1.0 and r["dm_stat"] == 0.0


def test_newey_west_lag0_is_population_variance():
    x = np.random.default_rng(1).normal(size=1000)
    assert np.isclose(newey_west_var(x, 0), x.var())


def test_newey_west_matches_direct_sum():
    x = np.random.default_rng(2).normal(size=300)
    lag = 7
    xc = x - x.mean()
    g = [np.dot(xc[: len(x) - k], xc[k:]) / len(x) for k in range(lag + 1)]
    direct = g[0] + 2 * sum((1 - k / (lag + 1)) * g[k] for k in range(1, lag + 1))
    assert np.isclose(newey_west_var(x, lag), direct)
    assert np.isclose(rectangular_var(x, lag), g[0] + 2 * sum(g[1:]))


def test_clear_difference_is_detected_with_sign():
    rng = np.random.default_rng(3)
    H = 24
    la = _window_losses(rng.normal(scale=0.8, size=3000 + H - 1), H)
    lb = _window_losses(rng.normal(scale=1.0, size=3000 + H - 1), H)
    r = dm_test(la, lb, H)
    assert r["dm_stat"] < 0 and r["p_value"] < 1e-6


def test_size_under_null_with_overlapping_windows():
    """Equal accuracy, stride-1 overlapping windows: rejection rate at 5% should be near 5%."""
    rng = np.random.default_rng(4)
    H, n, sims = 24, 2000, 400
    rej = 0
    for _ in range(sims):
        la = _window_losses(rng.normal(size=n + H - 1), H)
        lb = _window_losses(rng.normal(size=n + H - 1), H)
        rej += dm_test(la, lb, H)["p_value"] < 0.05
    assert 0.01 <= rej / sims <= 0.10, rej / sims


def test_ignoring_overlap_would_over_reject():
    """Sanity check that the HAC bandwidth matters: with lag 0 the same null rejects far too often."""
    rng = np.random.default_rng(5)
    H, n, sims = 24, 2000, 200
    rej = 0
    for _ in range(sims):
        d = _window_losses(rng.normal(size=n + H - 1), H) - _window_losses(rng.normal(size=n + H - 1), H)
        stat = d.mean() / np.sqrt(newey_west_var(d, 0) / n)
        rej += abs(stat) > 1.96
    assert rej / sims > 0.3


def test_holm():
    p = pd.Series({"a": 0.01, "b": 0.04, "c": 0.03})
    adj = holm(p)
    assert np.isclose(adj["a"], 0.03) and np.isclose(adj["c"], 0.06) and np.isclose(adj["b"], 0.06)


def test_run_foundation_pairs(tmp_path):
    """Synthetic set: trained linear + best, a zero-shot model, its decoupled flavour and a fine-tuned variant."""
    from srp26.bench.dm import run_foundation
    rng = np.random.default_rng(7)
    H, n = 24, 500

    def put(sub, model, scale, seeds=(2024,), length=n):
        d = tmp_path / sub / "ETTh1" / f"H{H}" / model
        d.mkdir(parents=True, exist_ok=True)
        for s in seeds:
            np.save(d / f"s{s}.wmse.npy", _window_losses(rng.normal(scale=scale, size=length + H - 1), H).astype(np.float32))

    put("final", "linear", 1.0, (2024, 2025, 2026))
    put("final", "tf_rfft", 0.9, (2024, 2025, 2026))
    put("foundation_s1", "chronos_t5", 1.2)
    put("foundation_s1", "chronos_t5_fourier", 1.3)
    put("finetune", "chronos_t5_lora", 1.1, (2024, 2025, 2026))
    put("finetune", "ttm_ft", 1.0, (2024,), length=30)  # stride-H result: must be skipped
    df = run_foundation(tmp_path)
    kinds = set(zip(df.A, df.B, df.kind))
    assert ("fm:chronos_t5", "linear", "fm_vs_linear") in kinds
    assert ("fm:chronos_t5", "tf_rfft", "fm_vs_best") in kinds
    assert ("fm:chronos_t5_fourier", "fm:chronos_t5", "decouple_vs_raw") in kinds
    assert ("ft:chronos_t5_lora", "fm:chronos_t5", "finetune_vs_zeroshot") in kinds
    assert not any("ttm_ft" in a for a in df.A)
    assert (df[df.A == "fm:chronos_t5"].dm_stat > 0).all()  # worse than linear and the best model
