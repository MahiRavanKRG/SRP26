"""Stage 2a: zero-shot foundation models on the v2 bench (protocol §4 Tier 2).

Single run:
    uv run python -m srp26.bench.foundation --set local --dataset ETTh1 --horizon 96 --model timesfm [--fourier]

Job list (also reachable through ``srp26.bench.run --jobs``, which dispatches on ``phase``):
    uv run python -m srp26.bench.foundation --set bigmama --jobs configs/v2/jobs_stage2_foundation.jsonl --shard 0 --n-shards 8

Rules (protocol §8 "Stage 2 implementation record"):
- Data comes from ``build_bundle`` (train-only scaler, canonical splits, checksum
  verification); inputs are the scaled L=336 lookbacks; metrics in scaled space.
- Evaluation windows are the NON-OVERLAPPING test windows 0, H, 2H, ... of the
  v2 test dataset (stride = H), which covers the whole test period once. The
  indices are stored in the result so trained models can be re-scored on the
  same windows (``srp26.bench.report --foundation-compare``).
- Metrics come from ``StreamingEvaluator`` with the seasonal naive of the
  dataset's daily period: the identical metric set used for trained models.
- ``--fourier`` = Fourier decoupling (FCMath): the model forecasts the residual
  ``x_res`` of the top-3 rFFT base, and the extrapolated base ``y_base`` is added.

Stage 3 additions (2026-11-27):
- ``--decouple {none,fourier,trend_fourier}``. ``fourier`` is the old ``--fourier``
  (same result names). ``trend_fourier`` is the FCMath-Tuned flavour of
  ``fresh_experiments/run_chronos_vs_fcmath.py``: a per-series least-squares
  line plus the top-3 rFFT harmonics of the detrended lookback form the base; the
  model forecasts ``x - x_base`` and the extrapolated line + harmonics are added.
  ``trend_fourier_base`` scores that base alone (suffix ``_trendfourier``).
- ``--windows stride1`` scores EVERY stride-1 test window (the windows trained
  models are scored on), saving per-window MSE/MAE (``s<seed>.wmse.npy`` /
  ``.wmae.npy``) under ``results/v2/<set>/foundation_s1/`` so Diebold--Mariano
  tests against trained models are possible. Long jobs are split into contiguous
  window parts (``--part i --n-parts k``); each part stores its evaluator
  state and the last part to finish merges them into the final result.
- ``ttm_r2``: IBM Granite TTM-R2 (``ibm-granite/granite-timeseries-ttm-r2``,
  revisions 512-{96,192,336,720}-r2), which has native heads for all four
  horizons; TTM-R1 (``ttm``) only has H=96.

Results are immutable: an existing result file is skipped, never overwritten.
"""

import argparse
import copy
import json
import logging
import math
import os
import time
import warnings
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
import torch

from srp26.bench import HARNESS_VERSION
from srp26.bench.data import build_bundle
from srp26.bench.env import REPO_ROOT, get_device, provenance, seed_everything
from srp26.bench.metrics import StreamingEvaluator, seasonal_naive
from srp26.fourier import extract_and_extrapolate_fourier_base_torch

SEQ_LEN = 336
FOURIER_TOP_K = 3
CHRONOS_T5_SAMPLES = 20
TTM_HORIZON = 96
FOUNDATION_MODELS = ("timesfm", "chronos_bolt", "chronos_t5", "ttm", "ttm_r2", "fourier_base", "trend_fourier_base")
DECOUPLABLE = ("timesfm", "chronos_bolt", "chronos_t5", "ttm", "ttm_r2")
TTM_MODELS = ("ttm", "ttm_r2")  # need the separate envs/ttm environment
STOCHASTIC = ("chronos_t5",)  # sampled forecasts: run with several seeds; all others are deterministic
DECOUPLE_MODES = ("none", "fourier", "trend_fourier")
DECOUPLE_SUFFIX = {"none": "", "fourier": "_fourier", "trend_fourier": "_trendfourier"}
WINDOW_MODES = ("stride_h", "stride1")
HF_IDS = {
    "timesfm": "google/timesfm-2.5-200m-pytorch",
    "chronos_bolt": "amazon/chronos-bolt-base",
    "chronos_t5": "amazon/chronos-t5-tiny",
    "ttm": "ibm-granite/granite-timeseries-ttm-r1",
    "ttm_r2": "ibm-granite/granite-timeseries-ttm-r2",
}
# TTM-R2 revisions with context 512 (the shortest R2 context that has all four horizons; granite-tsfm 0.3.12
# resources/model_paths_config/ttm.yaml). The 512-96 model is the repository's main revision.
TTM_R2_REVISIONS = {96: "main", 192: "512-192-r2", 336: "512-336-r2", 720: "512-720-r2"}
# Series (= window x channel) per model call; tuned for a 6 GB laptop GPU, larger is fine on the cluster.
DEFAULT_SERIES_BATCH = {"timesfm": 256, "chronos_bolt": 128, "chronos_t5": 64, "ttm": 256, "ttm_r2": 256,
                        "fourier_base": 4096, "trend_fourier_base": 4096}
MAX_SERIES_PER_CHUNK = 4096  # windows are processed in chunks of at most this many series


# --------------------------------------------------------------------------
# Window selection and Fourier helpers (pure functions, unit-tested)
# --------------------------------------------------------------------------


def stride_h_indices(n_test: int, horizon: int, max_windows: Optional[int] = None) -> np.ndarray:
    """Non-overlapping test windows: dataset indices 0, H, 2H, ... (< n_test)."""
    idx = np.arange(0, n_test, horizon, dtype=np.int64)
    return idx[:max_windows] if max_windows else idx


def fourier_base_forecast(x: torch.Tensor, pred_len: int, top_k: int = FOURIER_TOP_K) -> torch.Tensor:
    """Zero-parameter reference: lookback mean + top-k rFFT harmonic extrapolation.

    ``extract_and_extrapolate_fourier_base_torch`` drops the DC bin, so ``y_base``
    has zero mean; the old benchmark scored ``y_base`` alone (mean omitted).
    """
    _, y_base, _ = extract_and_extrapolate_fourier_base_torch(x, pred_len=pred_len, top_k=top_k)
    return x.mean(dim=1, keepdim=True) + y_base


def fourier_decoupled(forecast_fn: Callable[[torch.Tensor], torch.Tensor], x: torch.Tensor, pred_len: int,
                      top_k: int = FOURIER_TOP_K) -> torch.Tensor:
    """FCMath decoupling: the model forecasts ``x_res`` (which keeps the mean), ``y_base`` is added back."""
    _, y_base, x_res = extract_and_extrapolate_fourier_base_torch(x, pred_len=pred_len, top_k=top_k)
    return forecast_fn(x_res) + y_base


def trend_fourier_base(x: torch.Tensor, pred_len: int, top_k: int = FOURIER_TOP_K):
    """FCMath-Tuned base (``FCMathTuned.extract_trend_and_fourier_base`` of
    ``fresh_experiments/run_chronos_vs_fcmath.py``), vectorized.

    Per series: least-squares line over t = 0..L-1 (``np.polyfit(deg=1)``), then the
    top-k non-DC rFFT harmonics of the detrended lookback, in-sample via irfft and
    extrapolated in closed form at t = L..L+H-1. ``x_base = line + harmonics`` (so
    ``x_res = x - x_base`` has no mean or slope), ``y_base`` = extrapolated line +
    harmonics. Computed in float64 like the NumPy original; returns float32.

    Returns ``(x_base [B, L, C], y_base [B, H, C], x_res [B, L, C])``.
    """
    xd = x.double()
    seq_len = xd.shape[1]
    t = torch.arange(seq_len, dtype=torch.float64, device=x.device).view(1, -1, 1)
    t_mean = t.mean()
    x_mean = xd.mean(dim=1, keepdim=True)
    slope = ((t - t_mean) * (xd - x_mean)).sum(dim=1, keepdim=True) / ((t - t_mean) ** 2).sum()
    intercept = x_mean - slope * t_mean
    trend_in = intercept + slope * t
    t_fut = torch.arange(seq_len, seq_len + pred_len, dtype=torch.float64, device=x.device).view(1, -1, 1)
    trend_fut = intercept + slope * t_fut
    h_in, h_fut, _ = extract_and_extrapolate_fourier_base_torch(xd - trend_in, pred_len=pred_len, top_k=top_k)
    x_base = (trend_in + h_in).float()
    y_base = (trend_fut + h_fut.double()).float()
    return x_base, y_base, x - x_base


def trend_fourier_decoupled(forecast_fn: Callable[[torch.Tensor], torch.Tensor], x: torch.Tensor, pred_len: int,
                            top_k: int = FOURIER_TOP_K) -> torch.Tensor:
    """FCMath-Tuned decoupling: the model forecasts ``x - (line + harmonics)``; the extrapolated base is added."""
    _, y_base, x_res = trend_fourier_base(x, pred_len, top_k)
    return forecast_fn(x_res) + y_base


def decoupled_forecast(fc: Callable[[torch.Tensor], torch.Tensor], decouple: str, horizon: int):
    if decouple == "none":
        return fc
    if decouple == "fourier":
        return lambda x: fourier_decoupled(fc, x, horizon)
    if decouple == "trend_fourier":
        return lambda x: trend_fourier_decoupled(fc, x, horizon)
    raise ValueError(f"Unknown decouple mode '{decouple}'. Known: {DECOUPLE_MODES}")


def part_range(n: int, part: int, n_parts: int) -> Tuple[int, int]:
    """Contiguous window range [start, stop) of part ``part`` of ``n_parts`` (sizes differ by at most 1)."""
    if not 0 <= part < n_parts:
        raise ValueError(f"part {part} outside 0..{n_parts - 1}")
    return (n * part) // n_parts, (n * (part + 1)) // n_parts


def select_indices(windows: str, n_test: int, horizon: int, max_windows: Optional[int] = None,
                   part: int = 0, n_parts: int = 1) -> np.ndarray:
    """Test-window indices for one job: stride-H (old protocol) or all stride-1 windows (optionally one part)."""
    if windows == "stride_h":
        if n_parts != 1:
            raise ValueError("parts are only used with --windows stride1")
        return stride_h_indices(n_test, horizon, max_windows)
    if windows != "stride1":
        raise ValueError(f"Unknown window mode '{windows}'. Known: {WINDOW_MODES}")
    n = min(n_test, max_windows) if max_windows else n_test
    lo, hi = part_range(n, part, n_parts)
    return np.arange(lo, hi, dtype=np.int64)


def _to_series(x: torch.Tensor) -> torch.Tensor:
    """[B, L, C] -> [B*C, L] (window-major, channel-minor)."""
    b, l, c = x.shape
    return x.permute(0, 2, 1).reshape(b * c, l)


def _from_series(s: torch.Tensor, b: int, c: int) -> torch.Tensor:
    """[B*C, H] -> [B, H, C]."""
    return s.reshape(b, c, -1).permute(0, 2, 1).contiguous()


# --------------------------------------------------------------------------
# Forecasters: callable [B, L, C] (CPU float32) -> [B, H, C] (CPU float32)
# --------------------------------------------------------------------------


class Forecaster:
    def __init__(self, name: str, fn: Callable[[torch.Tensor], torch.Tensor], info: Dict[str, object],
                 notes: List[str]):
        self.name, self.fn, self.info, self.notes = name, fn, info, notes

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        return self.fn(x)


def _load_timesfm(horizon: int, series_batch: int) -> Forecaster:
    from models.dsof_sd import TimesFMTeacher

    teacher = TimesFMTeacher(seq_len=SEQ_LEN, pred_len=horizon, model_id=HF_IDS["timesfm"],
                             per_core_batch_size=series_batch)
    teacher._ensure_loaded()  # fail here (not mid-evaluation) if the model cannot be built
    fc = teacher._model.forecast_config
    info = {"hf_id": HF_IDS["timesfm"], "precision": "fp32", "series_batch": series_batch,
            "forecast_config": {"max_context": fc.max_context, "max_horizon": fc.max_horizon,
                                "normalize_inputs": fc.normalize_inputs,
                                "use_continuous_quantile_head": fc.use_continuous_quantile_head,
                                "force_flip_invariance": fc.force_flip_invariance,
                                "infer_is_positive": fc.infer_is_positive,
                                "fix_quantile_crossing": fc.fix_quantile_crossing},
            "point": "point output (median quantile, index 5)"}
    notes = [f"ForecastConfig of models/dsof_sd.py TimesFMTeacher; compiled max_context={fc.max_context} "
             f"(336 rounded up to the 32-step patch, left-padded and masked), max_horizon={fc.max_horizon}"]
    return Forecaster("timesfm", teacher, info, notes)


def _load_chronos_bolt(device: torch.device, series_batch: int, hf_id: str) -> Forecaster:
    from chronos import ChronosBoltPipeline

    pipe = ChronosBoltPipeline.from_pretrained(hf_id, device_map=str(device),
                                               torch_dtype=torch.bfloat16)
    quantiles = [float(q) for q in pipe.quantiles]
    if 0.5 not in quantiles:
        raise RuntimeError(f"Chronos-Bolt quantiles {quantiles} contain no 0.5 level.")
    q_med = quantiles.index(0.5)

    def fn(x: torch.Tensor) -> torch.Tensor:
        b, _, c = x.shape
        series = _to_series(x)
        horizon = fn.horizon
        outs = []
        for i in range(0, series.shape[0], series_batch):
            with torch.no_grad(), warnings.catch_warnings():
                warnings.simplefilter("ignore")  # "prediction length > 64" advisory; long horizons are intended
                q = pipe.predict(series[i:i + series_batch], prediction_length=horizon, limit_prediction_length=False)
            outs.append(q[:, q_med, :].float().cpu())
        return _from_series(torch.cat(outs), b, c)

    info = {"hf_id": hf_id, "precision": "bf16", "series_batch": series_batch,
            "quantiles": quantiles, "median_index": q_med, "native_prediction_length": int(pipe.model_prediction_length)}
    notes = [f"point = 0.5 quantile (index {q_med} of {quantiles}); horizons > "
             f"{int(pipe.model_prediction_length)} use the pipeline's own autoregressive quantile roll-out"]
    return Forecaster("chronos_bolt", fn, info, notes)


def _load_chronos_t5(device: torch.device, series_batch: int, seed: int) -> Forecaster:
    from chronos import ChronosPipeline

    pipe = ChronosPipeline.from_pretrained(HF_IDS["chronos_t5"], device_map=str(device), torch_dtype=torch.bfloat16)
    logging.getLogger("chronos").setLevel(logging.ERROR)  # silence the per-call "prediction length > 64" warning

    def fn(x: torch.Tensor) -> torch.Tensor:
        b, _, c = x.shape
        series = _to_series(x)
        outs = []
        for i in range(0, series.shape[0], series_batch):
            with torch.no_grad():
                samples = pipe.predict(series[i:i + series_batch], prediction_length=fn.horizon,
                                       num_samples=CHRONOS_T5_SAMPLES, limit_prediction_length=False)
            outs.append(torch.quantile(samples.float(), 0.5, dim=1))  # [N, S, H] -> [N, H]
        return _from_series(torch.cat(outs), b, c)

    info = {"hf_id": HF_IDS["chronos_t5"], "precision": "bf16", "series_batch": series_batch,
            "num_samples": CHRONOS_T5_SAMPLES, "torch_seed": seed,
            "native_prediction_length": int(pipe.model.config.prediction_length)}
    notes = [f"point = median over {CHRONOS_T5_SAMPLES} samples (mean of the two middle samples); the old suite "
             "used num_samples=1 (a single random draw), not replicated",
             f"torch seeded with {seed} immediately before inference; sampling also depends on batch composition",
             "horizons > 64 use the pipeline's autoregressive roll-out (median sample appended to the context)"]
    return Forecaster("chronos_t5", fn, info, notes)


def _load_ttm(device: torch.device, horizon: int) -> Forecaster:
    if horizon != TTM_HORIZON:
        raise ValueError(f"TTM-R1 ({HF_IDS['ttm']}) only supports H={TTM_HORIZON}; refusing H={horizon}.")
    try:
        from tsfm_public import TinyTimeMixerForPrediction
    except ImportError as exc:
        raise RuntimeError("TTM unavailable: run TTM jobs with the separate env in envs/ttm "
                           "(granite-tsfm 0.3.12 needs torch>=2.10; the main v2 env pins torch 2.8).") from exc
    model = TinyTimeMixerForPrediction.from_pretrained(HF_IDS["ttm"]).to(device).eval()
    ctx = int(model.config.context_length)

    def fn(x: torch.Tensor) -> torch.Tensor:
        pad = ctx - x.shape[1]
        if pad < 0:
            raise ValueError(f"lookback {x.shape[1]} longer than TTM context {ctx}")
        xp = torch.cat([x[:, :1, :].repeat(1, pad, 1), x], dim=1)
        with torch.no_grad():
            out = model(past_values=xp.to(device)).prediction_outputs
        return out[:, :horizon, :].float().cpu()

    info = {"hf_id": HF_IDS["ttm"], "precision": "fp32", "context_length": ctx}
    notes = [f"context {ctx}: the 336-step lookback is left-padded by repeating its first value "
             f"({ctx - SEQ_LEN} steps), as in the old suite"]
    return Forecaster("ttm", fn, info, notes)


def _load_ttm_r2(device: torch.device, horizon: int) -> Forecaster:
    if horizon not in TTM_R2_REVISIONS:
        raise ValueError(f"TTM-R2: no context-512 checkpoint for H={horizon} (have {sorted(TTM_R2_REVISIONS)}).")
    try:
        from tsfm_public import TinyTimeMixerForPrediction
    except ImportError as exc:
        raise RuntimeError("TTM unavailable: run TTM jobs with the separate env in envs/ttm.") from exc
    rev = TTM_R2_REVISIONS[horizon]
    model = TinyTimeMixerForPrediction.from_pretrained(HF_IDS["ttm_r2"], revision=rev).to(device).eval()
    ctx, pl = int(model.config.context_length), int(model.config.prediction_length)
    if ctx != 512 or pl != horizon:
        raise RuntimeError(f"TTM-R2 revision {rev}: context {ctx}, prediction length {pl}; expected 512/{horizon}")

    def fn(x: torch.Tensor) -> torch.Tensor:
        pad = ctx - x.shape[1]
        xp = torch.cat([x[:, :1, :].repeat(1, pad, 1), x], dim=1)
        with torch.no_grad():
            out = model(past_values=xp.to(device)).prediction_outputs
        return out[:, :horizon, :].float().cpu()

    info = {"hf_id": HF_IDS["ttm_r2"], "revision": rev, "precision": "fp32", "context_length": ctx,
            "prediction_length": pl}
    notes = [f"TTM-R2 revision {rev} (native {pl}-step head, no rolling); context {ctx}: the 336-step lookback is "
             f"left-padded by repeating its first value ({ctx - SEQ_LEN} steps), the same rule as for TTM-R1"]
    return Forecaster("ttm_r2", fn, info, notes)


def _trend_fourier_base(horizon: int) -> Forecaster:
    info = {"top_k": FOURIER_TOP_K, "params": 0, "trend": "least-squares line (np.polyfit deg=1)"}
    notes = ["zero-parameter reference (FCMath-Tuned base): extrapolated least-squares line + top-3 rFFT harmonics "
             "of the detrended lookback"]
    return Forecaster("trend_fourier_base", lambda x: trend_fourier_base(x, horizon)[1], info, notes)


def _fourier_base(horizon: int) -> Forecaster:
    info = {"top_k": FOURIER_TOP_K, "params": 0}
    notes = ["zero-parameter reference: lookback mean + top-3 rFFT harmonic extrapolation "
             "(srp26.fourier.extract_and_extrapolate_fourier_base_torch); the old suite scored y_base without the mean"]
    return Forecaster("fourier_base", lambda x: fourier_base_forecast(x, horizon), info, notes)


_CACHE: Dict[str, object] = {}


def load_forecaster(model: str, horizon: int, device: torch.device, seed: int,
                    series_batch: Optional[int] = None, hf_id: Optional[str] = None) -> Forecaster:
    """Build (or reuse) a forecaster. At most one foundation model is kept in memory."""
    if model not in FOUNDATION_MODELS:
        raise ValueError(f"Unknown foundation model '{model}'. Known: {FOUNDATION_MODELS}")
    series_batch = series_batch or DEFAULT_SERIES_BATCH[model]
    # TimesFM is compiled for one max_horizon; TTM is H-specific; Chronos is horizon-agnostic.
    key = (model, horizon if model in ("timesfm", "ttm", "ttm_r2", "fourier_base", "trend_fourier_base") else None,
           series_batch, seed, hf_id)
    if _CACHE.get("key") == key:
        fc = _CACHE["fc"]
    else:
        _CACHE.clear()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        if model == "timesfm":
            fc = _load_timesfm(horizon, series_batch)
        elif model == "chronos_bolt":
            fc = _load_chronos_bolt(device, series_batch, hf_id or HF_IDS["chronos_bolt"])
        elif model == "chronos_t5":
            fc = _load_chronos_t5(device, series_batch, seed)
        elif model == "ttm":
            fc = _load_ttm(device, horizon)
        elif model == "ttm_r2":
            fc = _load_ttm_r2(device, horizon)
        elif model == "trend_fourier_base":
            fc = _trend_fourier_base(horizon)
        else:
            fc = _fourier_base(horizon)
        _CACHE.update(key=key, fc=fc)
    if hasattr(fc.fn, "__dict__"):
        fc.fn.horizon = horizon  # Chronos closures read the horizon at call time
    return fc


# --------------------------------------------------------------------------
# Run
# --------------------------------------------------------------------------


def resolve_decouple(fourier: bool = False, decouple: Optional[str] = None) -> str:
    """``--fourier`` (old flag) is ``decouple='fourier'``; both together must agree."""
    if decouple is None:
        return "fourier" if fourier else "none"
    if decouple not in DECOUPLE_MODES:
        raise ValueError(f"Unknown decouple mode '{decouple}'. Known: {DECOUPLE_MODES}")
    if fourier and decouple != "fourier":
        raise ValueError(f"--fourier conflicts with --decouple {decouple}")
    return decouple


def result_name(model: str, fourier=False) -> str:
    """Result/model name: ``fourier`` may be the old bool or a decouple mode string."""
    mode = fourier if isinstance(fourier, str) else ("fourier" if fourier else "none")
    return model + DECOUPLE_SUFFIX[mode]


def result_path(root: Path, dataset: str, horizon: int, model: str, fourier=False, seed: int = 2024,
                windows: str = "stride_h") -> Path:
    sub = "foundation" if windows == "stride_h" else "foundation_s1"
    return root / sub / dataset / f"H{horizon}" / result_name(model, fourier) / f"s{seed}.json"


def part_path(final_path: Path, part: int, n_parts: int) -> Path:
    return final_path.with_name(f"{final_path.stem}.part{part:03d}of{n_parts:03d}.pt")


def make_evaluator(horizon: int, dt_hours: float) -> StreamingEvaluator:
    return StreamingEvaluator(horizon, dt_hours, torch.device("cpu"))


def evaluate_forecaster(forecast: Callable[[torch.Tensor], torch.Tensor], test_ds, indices: np.ndarray,
                        horizon: int, dt_hours: float, snaive_period: int, channels: int, ev=None):
    """Score ``forecast`` on the selected test windows; returns (metrics, wmse, wmae) and fills ``ev``."""
    ev = ev if ev is not None else make_evaluator(horizon, dt_hours)
    chunk = max(1, MAX_SERIES_PER_CHUNK // channels)
    for start in range(0, len(indices), chunk):
        items = [test_ds[int(i)] for i in indices[start:start + chunk]]
        x = torch.stack([it[0] for it in items])
        y = torch.stack([it[1] for it in items])
        pred = forecast(x).float().cpu()
        if pred.shape != y.shape:
            raise RuntimeError(f"forecast shape {tuple(pred.shape)} != target shape {tuple(y.shape)}")
        if not torch.isfinite(pred).all():
            raise FloatingPointError("non-finite forecast")
        ev.update(pred, y, snaive=seasonal_naive(x, horizon, snaive_period))
    return ev.result(), ev.window_errors(), ev.window_abs_errors()


# ---- evaluator state (window parts are merged by summing the evaluator's accumulators) ----

_EV_SCALARS = ("n_elem", "sq_sum", "abs_sum", "snaive_sq_sum", "snaive_abs_sum")


def evaluator_state(ev: StreamingEvaluator) -> Dict[str, object]:
    return {**{k: getattr(ev, k) for k in _EV_SCALARS}, "step_sq": ev.step_sq.cpu().clone(),
            "band": copy.deepcopy(ev.band), "wmse": torch.from_numpy(ev.window_errors().copy()),
            "wmae": torch.from_numpy(ev.window_abs_errors().copy())}


def merge_states(states: List[Dict[str, object]], horizon: int, dt_hours: float) -> StreamingEvaluator:
    """Evaluator equivalent to one pass over all parts in order (sums of the same per-window terms)."""
    ev = make_evaluator(horizon, dt_hours)
    for s in states:
        for k in _EV_SCALARS:
            setattr(ev, k, getattr(ev, k) + s[k])
        ev.step_sq += s["step_sq"].to(ev.step_sq.dtype)
        for name, acc in s["band"].items():
            for k, v in acc.items():
                ev.band[name][k] += v
        ev.window_mse.append(s["wmse"])
        ev.window_mae.append(s["wmae"])
    return ev


def _write_result(path: Path, record: Dict, wmse: np.ndarray, wmae: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path.with_suffix(".wmse.npy"), wmse.astype(np.float32))
    np.save(path.with_suffix(".wmae.npy"), wmae.astype(np.float32))
    tmp = path.with_suffix(f".json.tmp{os.getpid()}")
    tmp.write_text(json.dumps(record, indent=1))
    tmp.replace(path)


def try_merge(path: Path, n_parts: int, horizon: int, dt_hours: float, n_windows: int) -> Optional[Path]:
    """Merge the window parts of ``path`` into the final result once all parts exist."""
    if path.exists():
        return path
    parts = [part_path(path, i, n_parts) for i in range(n_parts)]
    if not all(p.exists() for p in parts):
        missing = sum(not p.exists() for p in parts)
        print(f"[parts] {path.parent.name}/{path.name}: {n_parts - missing}/{n_parts} parts done")
        return None
    payloads = [torch.load(p, map_location="cpu", weights_only=False) for p in parts]
    starts = [pl["window_range"][0] for pl in payloads]
    stops = [pl["window_range"][1] for pl in payloads]
    if starts[0] != 0 or stops[-1] != n_windows or any(a != b for a, b in zip(stops[:-1], starts[1:])):
        raise RuntimeError(f"{path}: parts do not tile 0..{n_windows}: {list(zip(starts, stops))}")
    ev = merge_states([pl["state"] for pl in payloads], horizon, dt_hours)
    record = dict(payloads[0]["record"])
    record["metrics"] = ev.result()
    record["inference_time_sec"] = round(sum(pl["record"]["inference_time_sec"] for pl in payloads), 2)
    record["wall_time_sec"] = round(sum(pl["record"]["wall_time_sec"] for pl in payloads), 2)
    record["parts"] = [{"part": i, "window_range": [int(a), int(b)], "provenance": pl["record"]["provenance"],
                        "inference_time_sec": pl["record"]["inference_time_sec"],
                        "finished_utc": pl["record"]["finished_utc"]} for i, (pl, a, b) in enumerate(zip(payloads, starts, stops))]
    record["finished_utc"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    wmse, wmae = ev.window_errors(), ev.window_abs_errors()
    if len(wmse) != n_windows:
        raise RuntimeError(f"{path}: merged {len(wmse)} windows, expected {n_windows}")
    _write_result(path, record, wmse, wmae)
    print(f"[merged] {path.parent.name} {n_parts} parts -> mse={record['metrics']['mse']:.4f}")
    return path


def run_one(set_label: str, dataset: str, horizon: int, model: str, fourier: bool = False, seed: int = 2024,
            max_windows: Optional[int] = None, series_batch: Optional[int] = None,
            out_root: Optional[Path] = None, hf_id: Optional[str] = None, decouple: Optional[str] = None,
            windows: str = "stride_h", part: int = 0, n_parts: int = 1) -> Optional[Path]:
    decouple = resolve_decouple(fourier, decouple)
    if decouple != "none" and model not in DECOUPLABLE:
        raise ValueError(f"decoupling applies to foundation models {DECOUPLABLE}, not '{model}'.")
    if hf_id is not None and (model != "chronos_bolt" or max_windows is None):
        raise ValueError("--hf-id-override is a smoke-test aid for chronos_bolt only and requires --max-windows.")
    if model == "ttm" and horizon != TTM_HORIZON:
        raise ValueError(f"TTM-R1 only supports H={TTM_HORIZON}; refusing H={horizon}. Use ttm_r2.")
    if windows not in WINDOW_MODES:
        raise ValueError(f"Unknown window mode '{windows}'. Known: {WINDOW_MODES}")
    out_root = out_root or REPO_ROOT / "results" / "v2" / set_label
    path = result_path(out_root, dataset, horizon, model, decouple, seed, windows)
    if path.exists():
        print(f"[skip] {path.relative_to(out_root)} exists")
        return path
    ppath = part_path(path, part, n_parts) if n_parts > 1 else None
    if ppath is not None and ppath.exists():
        print(f"[skip] {ppath.relative_to(out_root)} exists")
        bundle = build_bundle(dataset, SEQ_LEN, horizon, batch_size=32, generator=seed_everything(seed))
        n = len(bundle.test_loader.dataset)
        return try_merge(path, n_parts, horizon, bundle.spec.dt_hours, min(n, max_windows) if max_windows else n)

    t0 = time.time()
    device = get_device()
    bundle = build_bundle(dataset, SEQ_LEN, horizon, batch_size=32, generator=seed_everything(seed))
    test_ds = bundle.test_loader.dataset
    indices = select_indices(windows, len(test_ds), horizon, max_windows, part, n_parts)
    fc = load_forecaster(model, horizon, device, seed, series_batch, hf_id)
    forecast = decoupled_forecast(fc, decouple, horizon)

    seed_everything(seed)  # Chronos-T5 sampling: seeded immediately before inference (per part)
    t_inf = time.time()
    ev = make_evaluator(horizon, bundle.spec.dt_hours)
    metrics, wmse, wmae = evaluate_forecaster(forecast, test_ds, indices, horizon, bundle.spec.dt_hours,
                                              bundle.spec.daily_period, bundle.spec.channels, ev)
    inference_sec = time.time() - t_inf

    notes = list(fc.notes)
    if decouple == "fourier":
        notes.append(f"Fourier decoupling: model forecasts x_res = x - x_base (top-{FOURIER_TOP_K} non-DC rFFT "
                     "harmonics, mean kept in x_res); prediction = model(x_res) + y_base")
    elif decouple == "trend_fourier":
        notes.append(f"trend-Fourier decoupling (FCMath-Tuned): x_base = least-squares line + top-{FOURIER_TOP_K} "
                     "non-DC rFFT harmonics of the detrended lookback; model forecasts x - x_base (zero mean and "
                     "slope); prediction = model(x_res) + extrapolated line + harmonics")
    if windows == "stride1":
        n_all = min(len(test_ds), max_windows) if max_windows else len(test_ds)
        eval_windows = {"rule": "all stride-1 test windows (the windows trained final runs are scored on)",
                        "stride": 1, "n": int(n_all), "n_test_stride1": len(test_ds), "max_windows": max_windows,
                        "first": 0, "last": int(n_all - 1), "n_parts": n_parts}
        if model in STOCHASTIC and n_parts > 1:
            notes.append(f"sampling seeded with {seed} at the start of each of the {n_parts} window parts")
    else:
        eval_windows = {"rule": "non-overlapping test windows, stride = H, from test window 0",
                        "stride": horizon, "n": int(len(indices)), "n_test_stride1": len(test_ds),
                        "max_windows": max_windows, "indices": indices.tolist()}
    record = {
        "harness_version": HARNESS_VERSION,
        "set": set_label, "phase": "foundation", "dataset": dataset, "pred_len": horizon, "seq_len": SEQ_LEN,
        "model": result_name(model, decouple), "base_model": model, "fourier": decouple == "fourier",
        "decouple": decouple, "seed": seed, "windows": windows,
        "model_info": {**fc.info, "hf_id_override": hf_id, "fourier_decoupling": decouple == "fourier",
                       "decouple": decouple, "fourier_top_k": FOURIER_TOP_K if decouple != "none" else None},
        "model_notes": notes,
        "eval_windows": eval_windows,
        "split": bundle.split, "dataset_sha256": bundle.sha256,
        "metrics": metrics, "seasonal_naive_period": bundle.spec.daily_period,
        "window_hours": horizon * bundle.spec.dt_hours,
        "daily_cycle_resolvable": horizon * bundle.spec.dt_hours >= 24.0,
        "inference_time_sec": round(inference_sec, 2),
        "wall_time_sec": round(time.time() - t0, 2),
        "provenance": provenance(device),
        "finished_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    if ppath is not None:
        ppath.parent.mkdir(parents=True, exist_ok=True)
        tmp = ppath.with_suffix(f".pt.tmp{os.getpid()}")
        torch.save({"record": record, "state": evaluator_state(ev),
                    "window_range": (int(indices[0]), int(indices[-1]) + 1) if len(indices) else (0, 0)}, tmp)
        tmp.replace(ppath)
        print(f"[part] foundation {dataset} H{horizon} {record['model']} s{seed} part {part + 1}/{n_parts} "
              f"windows {indices[0]}..{indices[-1]} ({record['wall_time_sec']}s)")
        return try_merge(path, n_parts, horizon, bundle.spec.dt_hours, eval_windows["n"])
    _write_result(path, record, wmse, wmae)
    print(f"[done] foundation {dataset} H{horizon} {record['model']} s{seed} windows={len(indices)} "
          f"mse={metrics['mse']:.4f} mae={metrics['mae']:.4f} ({record['wall_time_sec']}s)")
    return path


def run_job(set_label: str, job: Dict) -> Optional[Path]:
    return run_one(set_label, job["dataset"], job["horizon"], job["model"], bool(job.get("fourier", False)),
                   job.get("seed", 2024), job.get("max_windows"), job.get("series_batch"),
                   decouple=job.get("decouple"), windows=job.get("windows", "stride_h"),
                   part=job.get("part", 0), n_parts=job.get("n_parts", 1))


# --------------------------------------------------------------------------
# Stage-3 job lists (written by --write-stage3-jobs)
# --------------------------------------------------------------------------

DATASETS = ("ETTh1", "ETTh2", "ETTm1", "ETTm2", "electricity", "solar", "traffic", "weather")
HORIZONS = (96, 192, 336, 720)
SEEDS = (2024, 2025, 2026)
CHANNELS = {"ETTh1": 7, "ETTh2": 7, "ETTm1": 7, "ETTm2": 7, "electricity": 321, "solar": 137, "traffic": 862,
            "weather": 21}
# Approximate stride-1 test windows at H=96 (exact counts come from the bundle at run time; this only sizes parts).
N_TEST_H96 = {"ETTh1": 2785, "ETTh2": 2785, "ETTm1": 11425, "ETTm2": 11425, "electricity": 5166, "solar": 10417,
              "traffic": 3415, "weather": 10445}
# Series per second on one RTX PRO 6000, medians of the stage-2 stride-H runs on the large datasets
# (results/v2/bigmama/foundation/*/*.json, inference_time_sec). TTM-R2 not measured: assumed = TTM-R1 / 4.
SERIES_PER_SEC = {"timesfm": {96: 1934, 192: 1434, 336: 1133, 720: 633},
                  "chronos_bolt": {96: 1691, 192: 1005, 336: 347, 720: 116},
                  "chronos_t5": {96: 184, 192: 90, 336: 46, 720: 17},
                  "ttm": {96: 200000}, "ttm_r2": {h: 50000 for h in HORIZONS},
                  "fourier_base": {h: 5000 for h in HORIZONS}, "trend_fourier_base": {h: 5000 for h in HORIZONS}}
PART_TARGET_SEC = 5 * 3600  # each array task stays well inside the 24 h Slurm limit, also on slower GPUs


def estimated_seconds(model: str, dataset: str, horizon: int) -> float:
    n = N_TEST_H96[dataset] - (horizon - 96)
    return n * CHANNELS[dataset] / SERIES_PER_SEC[model][horizon]


def _expand(base: Dict, est_sec: float) -> List[Dict]:
    n_parts = max(1, int(math.ceil(est_sec / PART_TARGET_SEC)))
    if n_parts == 1:
        return [base]
    return [{**base, "part": i, "n_parts": n_parts} for i in range(n_parts)]


def stage3_foundation_jobs(models=("timesfm", "chronos_bolt", "chronos_t5", "ttm", "ttm_r2",
                                   "fourier_base", "trend_fourier_base")) -> List[Dict]:
    """All stride-1 foundation jobs: decouple modes for decouplable models, 3 seeds for stochastic ones."""
    jobs = []
    for d in DATASETS:
        for h in HORIZONS:
            for m in models:
                if m == "ttm" and h != TTM_HORIZON:
                    continue
                modes = DECOUPLE_MODES if m in DECOUPLABLE else ("none",)
                seeds = SEEDS if m in STOCHASTIC else (2024,)
                for mode in modes:
                    for s in seeds:
                        base = {"phase": "foundation", "dataset": d, "horizon": h, "model": m, "decouple": mode,
                                "seed": s, "windows": "stride1"}
                        jobs += _expand(base, estimated_seconds(m, d, h))
    return jobs


def stage3_strideh_jobs() -> List[Dict]:
    """Stride-H additions that complete the stage-2 table: trend_fourier flavour, TTM-R2, Chronos-T5 seeds."""
    jobs = []
    for d in DATASETS:
        for h in HORIZONS:
            def add(m, mode, s):
                jobs.append({"phase": "foundation", "dataset": d, "horizon": h, "model": m, "decouple": mode,
                             "seed": s, "windows": "stride_h"})
            for m in ("timesfm", "chronos_bolt", "chronos_t5", "ttm_r2") + (("ttm",) if h == TTM_HORIZON else ()):
                add(m, "trend_fourier", 2024)
            add("trend_fourier_base", "none", 2024)
            for mode in ("none", "fourier"):
                add("ttm_r2", mode, 2024)
            for mode in DECOUPLE_MODES:  # stage 2 ran Chronos-T5 with seed 2024 only
                for s in (2025, 2026):
                    add("chronos_t5", mode, s)
    return jobs


def _dsof_combos() -> List[Tuple[str, str]]:
    """(student, gate) pairs of configs/v2/jobs_stage2_dsof.jsonl, in that order."""
    seen = []
    for line in (REPO_ROOT / "configs" / "v2" / "jobs_stage2_dsof.jsonl").read_text().splitlines():
        if line.strip():
            j = json.loads(line)
            if (j["student"], j["gate"]) not in seen:
                seen.append((j["student"], j["gate"]))
    return seen


DSOF_NEW_DATASETS = ("ETTm1", "ETTm2", "electricity", "solar", "traffic", "weather")


def stage3_teacher_jobs() -> List[Dict]:
    return [{"phase": "dsof_teacher", "dataset": d, "horizon": h, "teacher": "timesfm"}
            for d in DSOF_NEW_DATASETS for h in HORIZONS]


def stage3_dsof_jobs() -> List[Dict]:
    return [{"phase": "dsof", "dataset": d, "horizon": h, "student": st, "gate": g, "seed": s, "teacher": "timesfm"}
            for d in DSOF_NEW_DATASETS for h in HORIZONS for st, g in _dsof_combos() for s in SEEDS]


def write_stage3_jobs(out_dir: Optional[Path] = None) -> Dict[str, int]:
    """Write configs/v2/jobs_stage3_*.jsonl. GPU split: big datasets and the heavy models on the RTX PRO 6000."""
    out_dir = out_dir or REPO_ROOT / "configs" / "v2"
    big = ("electricity", "solar", "traffic")
    s1 = stage3_foundation_jobs()
    sh = stage3_strideh_jobs()
    lists = {
        "jobs_stage3_foundation_6000.jsonl": [j for j in s1 if j["model"] in ("timesfm", "chronos_bolt")],
        "jobs_stage3_foundation_chronos_t5_6000.jsonl": [j for j in s1 if j["model"] == "chronos_t5"],
        "jobs_stage3_foundation_base_2070.jsonl": [j for j in s1 + sh if j["model"].endswith("_base")],
        "jobs_stage3_foundation_ttm.jsonl": [j for j in s1 + sh if j["model"] in TTM_MODELS],
        "jobs_stage3_foundation_strideh_6000.jsonl": [j for j in sh if j["model"] in ("timesfm", "chronos_bolt",
                                                                                     "chronos_t5")],
        "jobs_stage3_teacher_6000.jsonl": stage3_teacher_jobs(),
        "jobs_stage3_dsof_6000.jsonl": [j for j in stage3_dsof_jobs() if j["dataset"] in big],
        "jobs_stage3_dsof_2070.jsonl": [j for j in stage3_dsof_jobs() if j["dataset"] not in big],
    }
    covered = sum(len(v) for k, v in lists.items() if "foundation" in k)
    if covered != len(s1) + len(sh):
        raise RuntimeError(f"stage-3 foundation lists cover {covered} of {len(s1) + len(sh)} jobs")
    for name, jobs in lists.items():
        (out_dir / name).write_text("".join(json.dumps(j) + "\n" for j in jobs))
        print(f"{name}: {len(jobs)} jobs")
    return {k: len(v) for k, v in lists.items()}


def main() -> None:
    if "--write-stage3-jobs" in __import__("sys").argv:
        write_stage3_jobs()
        return
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--set", required=True)
    p.add_argument("--dataset")
    p.add_argument("--horizon", type=int)
    p.add_argument("--model", choices=FOUNDATION_MODELS)
    p.add_argument("--fourier", action="store_true", help="Fourier decoupling (suffix _fourier); = --decouple fourier.")
    p.add_argument("--decouple", choices=DECOUPLE_MODES, help="none | fourier | trend_fourier (suffix _trendfourier).")
    p.add_argument("--windows", choices=WINDOW_MODES, default="stride_h",
                   help="stride_h (old, results/.../foundation) or stride1 (results/.../foundation_s1).")
    p.add_argument("--part", type=int, default=0, help="stride1 only: window part index.")
    p.add_argument("--n-parts", type=int, default=1, help="stride1 only: number of contiguous window parts.")
    p.add_argument("--seed", type=int, default=2024)
    p.add_argument("--max-windows", type=int, help="Smoke tests only: evaluate the first N windows.")
    p.add_argument("--series-batch", type=int, help="Series per model call (default per model).")
    p.add_argument("--hf-id-override", help="Smoke tests only (chronos_bolt + --max-windows): load another "
                   "checkpoint, e.g. amazon/chronos-bolt-tiny when the base weights are not cached. Recorded.")
    p.add_argument("--jobs", help="JSONL job list (phase=foundation entries).")
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--n-shards", type=int, default=1)
    a = p.parse_args()
    if a.jobs:
        jobs = [json.loads(l) for l in Path(a.jobs).read_text().splitlines() if l.strip()]
        mine = jobs[a.shard::a.n_shards]
        print(f"shard {a.shard}/{a.n_shards}: {len(mine)} of {len(jobs)} jobs")
        failures = 0
        for j in mine:
            try:
                run_job(a.set, j)
            except Exception as exc:
                failures += 1
                print(f"[FAIL] {j}: {type(exc).__name__}: {exc}")
        print(f"shard {a.shard} finished, failures={failures}")
        raise SystemExit(1 if failures else 0)
    if not (a.dataset and a.horizon and a.model):
        p.error("--dataset, --horizon and --model are required without --jobs")
    run_one(a.set, a.dataset, a.horizon, a.model, a.fourier, a.seed, a.max_windows, a.series_batch,
            hf_id=a.hf_id_override, decouple=a.decouple, windows=a.windows, part=a.part, n_parts=a.n_parts)


if __name__ == "__main__":
    main()
