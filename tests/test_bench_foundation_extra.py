"""Stage-3 tests: trend-Fourier decoupling (FCMath-Tuned), stride-1 foundation evaluation with window parts,
TTM-R2 configuration and the stage-3 job lists (srp26/bench/foundation.py)."""

import json

import numpy as np
import pytest
import torch

from srp26.bench import foundation
from srp26.bench.metrics import StreamingEvaluator


def _reference_trend_fourier(x: np.ndarray, pred_len: int, top_k: int = 3):
    """Verbatim logic of FCMathTuned.extract_trend_and_fourier_base (fresh_experiments/run_chronos_vs_fcmath.py)."""
    L, C = x.shape
    x_base = np.zeros_like(x)
    y_base = np.zeros((pred_len, C), dtype=x.dtype)
    t_in = np.arange(L)
    t_future = np.arange(L, L + pred_len)
    for c in range(C):
        series = x[:, c]
        poly = np.polyfit(t_in, series, deg=1)
        trend_in = np.polyval(poly, t_in)
        trend_future = np.polyval(poly, t_future)
        detrended = series - trend_in
        fft_vals = np.fft.rfft(detrended)
        freqs = np.fft.rfftfreq(L)
        amps = np.abs(fft_vals)
        k = min(top_k, len(amps) - 1)
        top_indices = np.argsort(amps[1:])[-k:] + 1
        filtered_fft = np.zeros_like(fft_vals)
        filtered_fft[top_indices] = fft_vals[top_indices]
        harmonics_in = np.fft.irfft(filtered_fft, n=L)
        x_base[:, c] = trend_in + harmonics_in
        harmonics_future = np.zeros(pred_len, dtype=x.dtype)
        for idx in top_indices:
            amp = amps[idx] / (L / 2.0)
            harmonics_future += amp * np.cos(2.0 * np.pi * freqs[idx] * t_future + np.angle(fft_vals[idx]))
        y_base[:, c] = trend_future + harmonics_future
    return x_base, y_base


def test_trend_fourier_base_matches_original_numpy():
    rng = np.random.default_rng(0)
    t = np.arange(336)[:, None]
    x = (0.5 + 0.004 * t + np.sin(2 * np.pi * t / 24) + 0.3 * np.cos(2 * np.pi * t / 168 + 1.0)
         + 0.2 * rng.normal(size=(336, 4))).astype(np.float32)
    xb_ref, yb_ref = _reference_trend_fourier(x, 192)
    xb, yb, xr = foundation.trend_fourier_base(torch.from_numpy(x)[None], 192)
    assert np.allclose(xb[0].numpy(), xb_ref, atol=1e-4)
    assert np.allclose(yb[0].numpy(), yb_ref, atol=1e-4)
    assert torch.allclose(xr, torch.from_numpy(x)[None] - xb)


def test_trend_fourier_base_is_exact_on_a_line_and_on_bin_aligned_sines():
    L, H = 336, 96
    t = torch.arange(L + H, dtype=torch.float64)
    line = 2.0 - 0.01 * t
    x = line[:L].view(1, L, 1).float()
    _, yb, xr = foundation.trend_fourier_base(x, H)
    assert torch.allclose(yb[0, :, 0].double(), line[L:], atol=1e-4)  # harmonics of a zero residual are ~0
    assert xr.abs().max() < 1e-4
    # A pure bin-aligned sine (14 cycles of period 24) is NOT recovered exactly: the least-squares line absorbs part
    # of it and the detrended residual leaks into other bins. This is a property of the original FCMath-Tuned base,
    # so the port must reproduce the original here too, not the truth.
    s = torch.sin(2 * torch.pi * t / 24) + torch.cos(2 * torch.pi * t / 24)
    x2 = (3.0 + s[:L]).view(1, L, 1).float()
    _, yb2, _ = foundation.trend_fourier_base(x2, H)
    _, yb2_ref = _reference_trend_fourier(x2[0].numpy(), H)
    assert np.allclose(yb2[0].numpy(), yb2_ref, atol=1e-4)
    # the plain Fourier base (no detrend) recovers it exactly
    _, yb3, _ = foundation.extract_and_extrapolate_fourier_base_torch(x2.double() - 3.0, H, top_k=3)
    assert torch.allclose(yb3[0, :, 0], s[L:], atol=1e-4)


def test_trend_fourier_decoupling_adds_base_back():
    x = torch.randn(4, 336, 3)
    _, yb, xr = foundation.trend_fourier_base(x, 96)
    seen = {}

    def model(inp):
        seen["x"] = inp
        return torch.ones(inp.shape[0], 96, inp.shape[2])

    pred = foundation.trend_fourier_decoupled(model, x, 96)
    assert torch.allclose(seen["x"], xr) and torch.allclose(pred, yb + 1.0)
    assert seen["x"].mean(dim=1).abs().max() < 1e-4  # residual has zero mean (trend has an intercept)
    assert foundation.decoupled_forecast(model, "none", 96) is model


def test_result_names_keep_the_old_paths():
    assert foundation.result_name("timesfm", False) == "timesfm"
    assert foundation.result_name("timesfm", True) == "timesfm_fourier"
    assert foundation.result_name("timesfm", "fourier") == "timesfm_fourier"
    assert foundation.result_name("timesfm", "trend_fourier") == "timesfm_trendfourier"
    p_old = foundation.result_path(foundation.REPO_ROOT, "ETTh1", 96, "timesfm", True, 2024)
    assert p_old.parts[-5:] == ("foundation", "ETTh1", "H96", "timesfm_fourier", "s2024.json")
    p_s1 = foundation.result_path(foundation.REPO_ROOT, "ETTh1", 96, "timesfm", "none", 2024, "stride1")
    assert p_s1.parts[-5] == "foundation_s1"
    assert foundation.resolve_decouple(True, None) == "fourier"
    with pytest.raises(ValueError):
        foundation.resolve_decouple(True, "trend_fourier")


def test_stride1_indices_and_parts_tile_the_test_set():
    n = 2785
    assert foundation.select_indices("stride1", n, 96).tolist() == list(range(n))
    parts = [foundation.select_indices("stride1", n, 96, None, i, 7) for i in range(7)]
    assert np.concatenate(parts).tolist() == list(range(n))
    assert max(len(p) for p in parts) - min(len(p) for p in parts) <= 1
    assert foundation.select_indices("stride1", n, 96, max_windows=10).tolist() == list(range(10))
    assert foundation.select_indices("stride_h", n, 96).tolist() == foundation.stride_h_indices(n, 96).tolist()
    with pytest.raises(ValueError):
        foundation.select_indices("stride_h", n, 96, None, 0, 2)


def test_merged_part_states_equal_one_pass():
    g = torch.Generator().manual_seed(1)
    pred = torch.randn(40, 96, 3, generator=g)
    true = torch.randn(40, 96, 3, generator=g)
    full = StreamingEvaluator(96, 1.0, torch.device("cpu"))
    full.update(pred, true, snaive=true * 0.5)
    states = []
    for lo, hi in [(0, 13), (13, 27), (27, 40)]:
        ev = StreamingEvaluator(96, 1.0, torch.device("cpu"))
        ev.update(pred[lo:hi], true[lo:hi], snaive=true[lo:hi] * 0.5)
        states.append(foundation.evaluator_state(ev))
    merged = foundation.merge_states(states, 96, 1.0)
    a, b = full.result(), merged.result()
    for k, v in a.items():
        if isinstance(v, float):
            assert np.isclose(v, b[k], rtol=1e-10, atol=1e-12), k
    assert np.array_equal(full.window_errors(), merged.window_errors())
    assert np.array_equal(full.window_abs_errors(), merged.window_abs_errors())


def test_stride1_run_with_parts_saves_window_losses(tmp_path):
    kw = dict(seed=2024, max_windows=50, out_root=tmp_path, windows="stride1")
    whole = foundation.run_one("t", "ETTh1", 96, "trend_fourier_base", **kw)
    r = json.loads(whole.read_text())
    assert r["model"] == "trend_fourier_base" and r["eval_windows"]["n"] == 50 and r["windows"] == "stride1"
    wmse = np.load(whole.with_suffix(".wmse.npy"))
    assert wmse.shape == (50,) and np.isclose(wmse.astype(np.float64).mean(), r["metrics"]["mse"], rtol=1e-5)
    # the same job split into 3 window parts gives the same result
    out2 = tmp_path / "parts"
    paths = [foundation.run_one("t", "ETTh1", 96, "trend_fourier_base", seed=2024, max_windows=50, out_root=out2,
                                windows="stride1", part=i, n_parts=3) for i in (2, 0, 1)]
    assert paths[0] is None and paths[1] is None and paths[2] is not None  # merged when the last part finished
    r2 = json.loads(paths[2].read_text())
    assert np.isclose(r2["metrics"]["mse"], r["metrics"]["mse"], rtol=1e-10)
    assert np.array_equal(np.load(paths[2].with_suffix(".wmse.npy")), wmse)
    assert len(r2["parts"]) == 3


def test_ttm_r2_revisions_and_model_guards():
    assert set(foundation.TTM_R2_REVISIONS) == {96, 192, 336, 720}
    assert "ttm_r2" in foundation.DECOUPLABLE and "ttm_r2" in foundation.TTM_MODELS
    with pytest.raises(ValueError):
        foundation.run_one("t", "ETTh1", 96, "trend_fourier_base", decouple="fourier")
    with pytest.raises(ValueError):
        foundation.run_one("t", "ETTh1", 192, "ttm")


def test_stage3_job_lists():
    jobs = foundation.stage3_foundation_jobs()
    main = [j for j in jobs if j["model"] not in foundation.TTM_MODELS]
    ttm = [j for j in jobs if j["model"] in foundation.TTM_MODELS]
    assert all(j["windows"] == "stride1" for j in jobs)
    keys = {(j["dataset"], j["horizon"], j["model"], j["decouple"], j["seed"], j.get("part", 0)) for j in jobs}
    assert len(keys) == len(jobs)  # no duplicates
    assert {j["seed"] for j in jobs if j["model"] == "chronos_t5"} == {2024, 2025, 2026}
    assert {j["seed"] for j in jobs if j["model"] != "chronos_t5"} == {2024}
    assert not any(j["model"] == "ttm" and j["horizon"] != 96 for j in ttm)
    assert {j["horizon"] for j in ttm if j["model"] == "ttm_r2"} == {96, 192, 336, 720}
    assert not any(j["decouple"] != "none" for j in main if j["model"].endswith("_base"))
    for j in jobs:  # every part of a split job is present
        n = j.get("n_parts", 1)
        same = [k for k in jobs if (k["dataset"], k["horizon"], k["model"], k["decouple"], k["seed"])
                == (j["dataset"], j["horizon"], j["model"], j["decouple"], j["seed"])]
        assert sorted(k.get("part", 0) for k in same) == list(range(n))


# ------------------------------------------------- DSOF-SD memmap teacher cache (stage 3)

def _etth1_bundle():
    from srp26.bench.data import build_bundle
    from srp26.bench.env import seed_everything
    return build_bundle("ETTh1", 336, 96, 32, generator=seed_everything(0), eval_batch_size=256)


def test_dsof_float32_npy_cache_equals_legacy_cache(tmp_path):
    from srp26.bench import dsof

    bundle = _etth1_bundle()
    ref = dsof.build_teacher_cache(bundle, "fourier_base", 96, batch=512)  # legacy float32, in memory
    out = dsof.cache_npy_dir("fourier_base", "ETTh1", 96, tmp_path)
    dsof.build_teacher_cache_npy(bundle, "fourier_base", 96, out, batch=512)  # streamed, default dtype
    assert (out / "meta.json").exists() and not list(tmp_path.glob("*.tmp*"))
    loaded = dsof.load_or_build_cache(bundle, "fourier_base", 96, cache_dir=tmp_path)  # verifies alignment
    assert loaded["metadata"]["storage"] == "npy-float32-mmap"
    ds = dsof._split_datasets(bundle)
    for s in dsof.SPLITS:
        y = loaded[s]["y_teacher"]
        assert isinstance(y, np.memmap) and y.dtype == np.float32
        assert torch.equal(dsof.teacher_rows(y, 0, len(y)), ref[s]["y_teacher"])  # bit-identical
        assert torch.equal(loaded[s]["last_obs"], ref[s]["last_obs"])
    item = dsof.TeacherAlignedDataset(ds["train"], loaded["train"]["y_teacher"])[5]
    assert item[2].dtype == torch.float32 and torch.equal(item[2], ref["train"]["y_teacher"][5])
    assert (dsof.evaluate_teacher(loaded["test"]["y_teacher"], ds["test"], 96, 1.0, 24)
            == dsof.evaluate_teacher(ref["test"]["y_teacher"], ds["test"], 96, 1.0, 24))
    out2 = tmp_path / "copy"
    dsof.save_cache_npy(ref, out2)  # in-memory payload -> same files as the streamed build
    assert np.array_equal(np.load(out2 / "test_y_teacher.npy"), np.asarray(loaded["test"]["y_teacher"]))


def test_dsof_hard_gate_run_identical_with_npy_and_legacy_cache(tmp_path):
    """Short hard-gate run (1 warm + 1 distill epoch): float32 memmap cache == legacy .pt cache, bit for bit."""
    from srp26.bench import dsof

    bundle = _etth1_bundle()
    ref = dsof.build_teacher_cache(bundle, "fourier_base", 96, batch=512)
    dsof.save_cache(ref, dsof.cache_path("fourier_base", "ETTh1", 96, tmp_path / "pt"))
    dsof.save_cache_npy(ref, dsof.cache_npy_dir("fourier_base", "ETTh1", 96, tmp_path / "npy"))
    rec = {}
    for tag in ("pt", "npy"):
        p = dsof.run_one("t", "ETTh1", 96, "linear", "hard", 2024, teacher="fourier_base", epochs_override=(1, 1),
                         out_root=tmp_path / f"out_{tag}", cache_dir=tmp_path / tag)
        rec[tag] = json.loads(p.read_text())
    assert rec["npy"]["teacher_cache"]["storage"] == "npy-float32-mmap" and "storage" not in rec["pt"]["teacher_cache"]
    for k in ("metrics", "metrics_warm", "metrics_teacher", "gates"):
        assert rec["npy"][k] == rec["pt"][k], k


def test_dsof_float16_cache_is_opt_in(tmp_path, monkeypatch):
    from srp26.bench import dsof

    bundle = _etth1_bundle()
    ref = dsof.build_teacher_cache(bundle, "fourier_base", 96, batch=512)
    monkeypatch.setenv("SRP26_TEACHER_CACHE_DTYPE", "float16")
    out = dsof.cache_npy_dir("fourier_base", "ETTh1", 96, tmp_path)
    dsof.build_teacher_cache_npy(bundle, "fourier_base", 96, out, batch=512)
    loaded = dsof.load_cache_npy(out)
    assert loaded["metadata"]["storage"] == "npy-float16-mmap" and loaded["test"]["y_teacher"].dtype == np.float16
    assert torch.allclose(dsof.teacher_rows(loaded["test"]["y_teacher"], 0, 100), ref["test"]["y_teacher"][:100],
                          rtol=1e-3, atol=1e-3)
    monkeypatch.setenv("SRP26_TEACHER_CACHE_DTYPE", "float64")
    with pytest.raises(ValueError):
        dsof.cache_dtype()


def test_dsof_legacy_pt_cache_still_wins(tmp_path):
    from srp26.bench import dsof

    bundle = _etth1_bundle()
    ref = dsof.build_teacher_cache(bundle, "fourier_base", 96, batch=512)
    dsof.save_cache(ref, dsof.cache_path("fourier_base", "ETTh1", 96, tmp_path))
    loaded = dsof.load_or_build_cache(bundle, "fourier_base", 96, cache_dir=tmp_path)
    assert isinstance(loaded["test"]["y_teacher"], torch.Tensor)  # float32 stage-2 cache used unchanged
    assert "storage" not in loaded["metadata"]
    assert not dsof.cache_npy_dir("fourier_base", "ETTh1", 96, tmp_path).exists()
