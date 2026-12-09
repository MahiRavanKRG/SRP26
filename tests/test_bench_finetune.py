"""Tests for the fine-tuning flavours of the foundation models (srp26/bench/finetune.py)."""

import json

import numpy as np
import pytest
import torch

from srp26.bench import finetune as ft
from srp26.bench.foundation import fourier_decoupled

TRAINED_RUN_KEYS = {  # every key of a trained final run (srp26/bench/run.py)
    "harness_version", "set", "phase", "dataset", "pred_len", "seq_len", "model", "seed", "hparams", "model_info",
    "params", "split", "dataset_sha256", "epochs_run", "best_epoch", "train_time_sec", "val_mse", "val_curve",
    "window_hours", "daily_cycle_resolvable", "metrics", "seasonal_naive_period", "wall_time_sec", "provenance",
    "finished_utc",
}


def test_sample_and_gather():
    rng = np.random.default_rng(0)
    data = np.arange(100 * 3, dtype=np.float32).reshape(100, 3)
    pairs = ft.sample_pairs(100 - 10 - 5 + 1, 3, 50, rng)
    assert pairs.shape == (50, 2) and pairs[:, 0].max() <= 85 and pairs[:, 1].max() <= 2
    x, y = ft.gather_series(data, pairs, 10, 5)
    i, c = pairs[0]
    assert torch.equal(x[0], torch.from_numpy(data[i:i + 10, c]))
    assert torch.equal(y[0], torch.from_numpy(data[i + 10:i + 15, c]))
    # same seed -> same pairs (validation set identical across seeds and variants)
    assert np.array_equal(ft.sample_pairs(86, 3, 20, np.random.default_rng(ft.VAL_SEED)),
                          ft.sample_pairs(86, 3, 20, np.random.default_rng(ft.VAL_SEED)))


def test_fourier_split_is_the_zero_shot_base():
    g = torch.Generator().manual_seed(1)
    x, y = torch.randn(6, 336, generator=g), torch.randn(6, 96, generator=g)
    x_res, y_res, y_base = ft.fourier_split(x, y, 96)
    assert torch.allclose(y_res + y_base, y)
    # a model that returns its input's last value: compare with foundation.fourier_decoupled on [B, L, C]
    last = lambda s: s[:, -1:].repeat(1, 96)  # noqa: E731
    xb = x.T.unsqueeze(0)  # [1, L, 6]
    ref = fourier_decoupled(lambda z: z[:, -1:, :].repeat(1, 96, 1), xb, 96)[0].T  # [6, 96]
    assert torch.allclose(last(x_res) + y_base, ref, atol=1e-5)


class _ZeroTuner(ft.Tuner):
    base = "dummy"

    def __init__(self):
        self.module = torch.nn.Linear(1, 1)

    def predict(self, x):
        return torch.zeros(x.shape[0], 96)


def test_residual_variant_adds_the_base_back():
    x = torch.randn(4, 336, generator=torch.Generator().manual_seed(2))
    out = ft.point_forecast(_ZeroTuner(), x, fourier=True, horizon=96, batch=3)
    _, _, y_base = ft.fourier_split(x, torch.zeros(4, 96), 96)
    assert torch.allclose(out, y_base)
    assert torch.equal(ft.point_forecast(_ZeroTuner(), x, fourier=False, horizon=96, batch=3), torch.zeros(4, 96))


def _chronos_t5_or_skip(horizon=24):
    pytest.importorskip("chronos")
    pytest.importorskip("peft")
    try:
        return ft.ChronosT5Tuner(torch.device("cpu"), horizon, ft.RECIPES["lora"])
    except Exception as exc:  # weights not cached / offline
        pytest.skip(f"chronos-t5-tiny not loadable: {exc}")


def test_lora_attaches_and_only_adapters_train():
    tuner = _chronos_t5_or_skip()
    names = [n for n, p in tuner.module.named_parameters() if p.requires_grad]
    assert names and all("lora_" in n for n in names)
    assert all(any(f".{m}." in n for m in ("q", "v")) for n in names)  # only the q/v projections
    total = sum(p.numel() for p in tuner.module.parameters())
    trainable = sum(p.numel() for p in tuner.trainable_parameters())
    assert 0 < trainable < 0.05 * total
    g = torch.Generator().manual_seed(3)
    loss = tuner.loss(torch.randn(2, 64, generator=g), torch.randn(2, 24, generator=g))
    loss.backward()
    for n, p in tuner.module.named_parameters():
        assert (p.grad is not None) == p.requires_grad, n
    # trainable-state round trip only touches adapter weights
    state = tuner.trainable_state()
    with torch.no_grad():
        for p in tuner.trainable_parameters():
            p.add_(1.0)
    tuner.load_trainable_state(state)
    assert all(torch.equal(dict(tuner.module.named_parameters())[n], v) for n, v in state.items())


def test_bolt_lora_attaches_and_rolls_out():
    pytest.importorskip("chronos")
    pytest.importorskip("peft")
    try:  # bolt-tiny has Bolt-Base's architecture; the base weights are only cached on the cluster
        tuner = ft.ChronosBoltTuner(torch.device("cpu"), 192, ft.RECIPES["lora"], hf_id="amazon/chronos-bolt-tiny")
    except Exception as exc:
        pytest.skip(f"chronos-bolt-tiny not loadable: {exc}")
    names = [n for n, p in tuner.module.named_parameters() if p.requires_grad]
    assert names and all("lora_" in n for n in names)
    g = torch.Generator().manual_seed(4)
    x, y = torch.randn(3, 336, generator=g), torch.randn(3, 192, generator=g)
    tuner.loss(x, y).backward()  # trains on the first 64 steps (Bolt's head)
    assert all((p.grad is not None) == p.requires_grad for p in tuner.module.parameters())
    assert tuner.predict(x).shape == (3, 192)  # longer horizons via the pipeline roll-out


def test_result_schema_matches_trained_runs(tmp_path, monkeypatch):
    _chronos_t5_or_skip()
    from srp26.bench.data import DATASETS
    from srp26.bench.env import DATA_DIR
    if not (DATA_DIR / DATASETS["ETTh1"].filename).exists():
        pytest.skip("ETTh1 not available (set SRP26_DATA_DIR)")
    monkeypatch.setattr(ft, "get_device", lambda: torch.device("cpu"))
    p = ft.run_one("test", "ETTh1", 96, "chronos_t5_lora_fourier", seed=2024, max_windows=2, series_per_epoch=4,
                   max_epochs=1, val_series=4, out_root=tmp_path)
    r = json.loads(p.read_text())
    assert TRAINED_RUN_KEYS <= set(r), TRAINED_RUN_KEYS - set(r)
    assert r["phase"] == "finetune" and r["fourier"] is True and r["eval_windows"]["n"] == 2
    assert len(np.load(p.with_suffix(".wmse.npy"))) == 2 and len(np.load(p.with_suffix(".wmae.npy"))) == 2
    assert np.isclose(np.load(p.with_suffix(".wmse.npy")).astype(np.float64).mean(), r["metrics"]["mse"], rtol=1e-5)
    assert ft.run_one("test", "ETTh1", 96, "chronos_t5_lora_fourier", seed=2024, out_root=tmp_path) == p  # immutable


def test_make_jobs(tmp_path):
    zs = tmp_path / "zs"
    for d in ("ETTh1", "traffic"):
        f = zs / "foundation" / d / "H96" / "chronos_t5" / "s2024.json"
        f.parent.mkdir(parents=True)
        f.write_text(json.dumps({"inference_time_sec": 2.0 if d == "ETTh1" else 168.0, "model_info": {"precision": "bf16"},
                                 "eval_windows": {"n": 30, "n_test_stride1": 3000}}))
    lists = ft.make_jobs(zs, tmp_path / "out")
    jobs = [j for js in lists.values() for j in js]
    t5 = {(j["dataset"], j["seed"]): j for j in jobs if j["variant"] == "chronos_t5_lora" and j["horizon"] == 96}
    assert t5[("ETTh1", 2024)]["eval_stride"] == 1          # 2 s * 100 * 2 = 400 s  -> stride 1
    assert t5[("traffic", 2024)]["eval_stride"] == "H"      # 168 s * 100 * 2 = 9.3 h -> stride H
    assert all(j["horizon"] == 96 for j in lists["ttm"] if j["variant"] == "ttm_ft")
    assert {j["horizon"] for j in lists["ttm"] if j["variant"] == "ttm_r2_ft"} == {96, 192, 336, 720}
    n_chronos = 4 * 8 * 4 * 3
    assert len(jobs) == n_chronos + 8 * 3 + 8 * 4 * 3


def test_every_variant_base_has_a_batch_size():
    """Regression: ttm_r2_ft failed on the cluster with KeyError 'ttm_r2' (SERIES_BATCH had no entry)."""
    from srp26.bench.finetune import SERIES_BATCH, VARIANTS
    assert {v["base"] for v in VARIANTS.values()} <= set(SERIES_BATCH)
