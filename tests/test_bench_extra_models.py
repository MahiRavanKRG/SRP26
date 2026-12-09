"""Tests for the seven earlier models ported into the v2 harness (srp26/bench/models_extra.py).

Equivalence tests load the original classes from fresh_experiments/models.py and models/baselines.py,
copy their weights into the ported versions and require identical outputs.
"""

import importlib.util
import json
from pathlib import Path

import pytest
import torch

from srp26.bench import models_extra as mx
from srp26.bench.env import REPO_ROOT
from srp26.bench.models import ALL_MODELS, EXTRA_MODELS, TIER1_TRAINED, TRANSFORM_MODELS, model_defaults

L, H, C, B = 336, 96, 7, 4


def _load(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def fresh():
    return _load(REPO_ROOT / "fresh_experiments" / "models.py", "fresh_models_orig")


@pytest.fixture(scope="module")
def sept():
    return _load(REPO_ROOT / "models" / "baselines.py", "sept_baselines_orig")


def _x(b=B, c=C, l=L, seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(b, l, c, generator=g) * 2 + 1


# ------------------------------------------------------------------ registry / protocol

def test_registry_and_protocol_defaults():
    assert EXTRA_MODELS == mx.EXTRA_TRAINED and len(EXTRA_MODELS) == 7
    assert set(EXTRA_MODELS) <= set(ALL_MODELS)
    assert not set(EXTRA_MODELS) & set(TIER1_TRAINED + TRANSFORM_MODELS)  # original grid untouched
    for m in EXTRA_MODELS:
        assert model_defaults(m, "traffic") == {"batch_size": 32, "max_epochs": 30, "patience": 5, "tune_lr": True}


@pytest.mark.parametrize("name", mx.EXTRA_TRAINED)
@pytest.mark.parametrize("h", [96, 720])
def test_shapes_forward_backward(name, h):
    torch.manual_seed(0)
    m, info = mx.build_extra_model(name, L, h, C, cycle_len=24)
    n_params = sum(p.numel() for p in m.parameters() if p.requires_grad)
    print(f"{name} H{h} C{C}: {n_params} params, source {info['source']}")
    x, cyc = _x(), torch.arange(B) * 5
    y = m(x, cyc)
    assert y.shape == (B, h, C) and torch.isfinite(y).all()
    y.pow(2).mean().backward()
    grads = [p.grad for p in m.parameters() if p.requires_grad]
    assert all(g is not None and torch.isfinite(g).all() for g in grads)


# ------------------------------------------------------------------ equivalence with the sources

@pytest.mark.parametrize("ported,orig_name,kwargs", [
    ("TwoStageFourierAttentionNet", "TwoStageFourierAttentionNet", dict(d_model=64, n_heads=4, num_layers=2, dropout=0.1)),
    ("TwoStageFourierPatchAttentionNet", "TwoStageFourierPatchAttentionNet",
     dict(patch_len=16, stride=8, d_model=64, n_heads=4, num_layers=2, dropout=0.2)),
    ("TwoStageFourierCrossAttentionNet", "TwoStageFourierTQNet", dict(n_heads=4, d_mlp=128, dropout=0.1)),
    ("GenuineTQNet", "GenuineTQNet", dict(period_w=24, d_model=64, n_heads=4, d_mlp=128, dropout=0.1)),
])
def test_nov_models_match_source(fresh, ported, orig_name, kwargs):
    torch.manual_seed(1)
    orig = getattr(fresh, orig_name)(L, H, C, **kwargs).eval()
    new = getattr(mx, ported)(L, H, C, **kwargs).eval()
    new.load_state_dict(orig.state_dict(), strict=True)
    with torch.no_grad():
        if ported == "GenuineTQNet":  # zero-initialised query table: randomise to exercise the gather
            orig.theta_tq.normal_()
            new.theta_tq.copy_(orig.theta_tq)
    x, cyc = _x(), torch.tensor([0, 7, 30, 101])
    with torch.no_grad():
        torch.testing.assert_close(new(x, cyc), orig(x, cyc), rtol=1e-5, atol=1e-5)


def test_tqnet_chunking_is_exact():
    torch.manual_seed(2)
    m = mx.GenuineTQNet(L, H, 5, period_w=24, dropout=0.0)
    with torch.no_grad():
        m.theta_tq.normal_()
    x, cyc = _x(b=6, c=5), torch.arange(6)
    m.train()
    y_full = m(x, cyc)
    y_full.pow(2).mean().backward()
    g_full = [p.grad.clone() for p in m.parameters()]
    m.zero_grad()
    m.max_rows = 7  # 30 rows -> 5 checkpointed chunks
    y_chunk = m(x, cyc)
    y_chunk.pow(2).mean().backward()
    torch.testing.assert_close(y_chunk, y_full, rtol=1e-5, atol=1e-6)
    for a, b in zip(g_full, [p.grad for p in m.parameters()]):
        torch.testing.assert_close(b, a, rtol=1e-4, atol=1e-6)
    m.eval()
    with torch.no_grad():
        torch.testing.assert_close(m(x, cyc), y_full, rtol=1e-5, atol=1e-6)


def _copy_dlinear(new, orig):
    new.Linear_Seasonal.load_from_linears(orig.Linear_Seasonal)
    new.Linear_Trend.load_from_linears(orig.Linear_Trend)


def test_freq_dlinear_matches_source(sept):
    torch.manual_seed(3)
    orig = sept.FreqEnhancedDLinear(L, H, C)
    new = mx.FreqEnhancedDLinear(L, H, C)
    _copy_dlinear(new.time_backbone, orig.time_backbone)
    new.spectral_backbone.Spectral_Linear_Real.load_from_linears(orig.spectral_backbone.Spectral_Linear_Real)
    new.spectral_backbone.Spectral_Linear_Imag.load_from_linears(orig.spectral_backbone.Spectral_Linear_Imag)
    with torch.no_grad():
        orig.alpha_raw.fill_(0.3)
        new.alpha_raw.fill_(0.3)
        torch.testing.assert_close(new(_x()), orig(_x()), rtol=1e-5, atol=1e-5)


def test_wavelet_dlinear_matches_source_and_chunks(sept):
    torch.manual_seed(4)
    orig = sept.WaveletEnhancedDLinear(L, H, C)
    new = mx.WaveletEnhancedDLinear(L, H, C)
    _copy_dlinear(new.time_backbone, orig.time_backbone)
    for i, proj in enumerate(new.wavelet_backbone.projections):
        proj.load_from_linears(orig.wavelet_backbone.projections[i])
    new.wavelet_backbone.final_proj.load_from_linears(orig.wavelet_backbone.final_proj)
    with torch.no_grad():
        ref = orig(_x())
        torch.testing.assert_close(new(_x()), ref, rtol=1e-5, atol=1e-5)
        new.wavelet_backbone.max_rows = 5
        torch.testing.assert_close(new(_x()), ref, rtol=1e-5, atol=1e-5)


def test_freq_mlp_matches_source_and_revin(sept):
    torch.manual_seed(5)
    orig = sept.FreqMLP(L, H, C)
    new = mx.FreqMLP(L, H, C)
    new.load_state_dict(orig.state_dict(), strict=True)
    x = _x()
    with torch.no_grad():
        torch.testing.assert_close(new(x), orig(x))
        wrapped = mx.RevINWrapped(new)
        mu, sd = x.mean(1, keepdim=True), torch.sqrt(x.var(1, keepdim=True, unbiased=False) + 1e-5)
        torch.testing.assert_close(wrapped(x), orig((x - mu) / sd) * sd + mu, rtol=1e-5, atol=1e-5)


def test_channel_linear_init_distribution():
    torch.manual_seed(6)
    cl = mx.ChannelLinear(50, 336, 96)
    bound = 1 / 336 ** 0.5
    assert cl.weight.abs().max() <= bound and cl.weight.abs().max() > 0.95 * bound
    assert abs(cl.weight.std().item() - bound / 3 ** 0.5) < 0.02 * bound


# ------------------------------------------------------------------ job lists

def test_extra_job_lists():
    from srp26.bench import grid
    lr = grid.lrsel_jobs(EXTRA_MODELS)
    assert len(lr) == 7 * 8 * 4 * 4 and {j["model"] for j in lr} == set(EXTRA_MODELS)
    fin = grid.extra_final_jobs()
    assert len(fin) == 7 * 8 * 4 * 3
    assert len(grid.lrsel_jobs()) == 2048  # original list unchanged
    small, big = grid._split_gpu(fin)
    assert len(small) + len(big) == len(fin) and all(j["dataset"] in grid.BIG for j in big)


def test_select_lr_extra_merge_keeps_original_cells(tmp_path, monkeypatch):
    from srp26.bench import grid, run
    sel = tmp_path / "selected_lr.json"
    original = json.loads((REPO_ROOT / "configs" / "v2" / "selected_lr.json").read_text())
    sel.write_text(json.dumps(original))
    monkeypatch.setattr(grid, "SELECTED_LR_FILE", sel)
    monkeypatch.setattr(grid, "REPO_ROOT", tmp_path)
    # fake lrsel results: one extra cell with best LR in the interior of the grid
    for lr, v in zip(run.LR_GRID, [0.5, 0.3, 0.4, 0.6]):
        p = run.result_path(tmp_path / "results" / "v2" / "fake", "lrsel", "ETTh1", 96, "ftq_net", 2024, lr)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps({"val_mse": v}))
    grid.select_lr("fake", allow_partial=True, extra=True)
    merged = json.loads(sel.read_text())
    assert {k: merged[k] for k in original} == original
    assert merged["ETTh1|96|ftq_net"] == 5e-4
    assert len(merged) == len(original) + 1
