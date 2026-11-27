"""Stage 3: fine-tuned foundation models on the v2 bench (same data, metrics and result schema).

Single run:
    uv run python -m srp26.bench.finetune --set local --dataset ETTh1 --horizon 96 --variant chronos_t5_lora --seed 2024

Job list (one JSON object per line, ``phase: finetune``):
    uv run python -m srp26.bench.finetune --set bigmama --jobs configs/v2/jobs_stage3_finetune_6000.jsonl --shard 0 --n-shards 8
TTM jobs need the separate TTM env (granite-tsfm needs torch >= 2.10):
    envs/ttm/.venv/bin/python -m srp26.bench.finetune --set bigmama --jobs configs/v2/jobs_stage3_finetune_ttm.jsonl

Build the job lists (time estimates from the zero-shot v2 results, see ``estimate_eval_sec``):
    uv run python -m srp26.bench.finetune --make-jobs --zero-shot-root D:/uni/SRP26/results/v2/bigmama

Variants
    chronos_t5_lora            LoRA on Chronos-T5-tiny, raw series
    chronos_t5_lora_fourier    LoRA on Chronos-T5-tiny on the top-3 Fourier residual (FCMath + LoRA)
    chronos_bolt_lora          LoRA on Chronos-Bolt-Base, raw series
    chronos_bolt_lora_fourier  LoRA on Chronos-Bolt-Base on the Fourier residual
    ttm_ft                     TTM-R1, backbone frozen, decoder + head fine-tuned (granite-tsfm recipe), H=96 only

Protocol (identical for every dataset; written into every result under ``hparams``/``model_notes``):
- Data: ``build_bundle`` (train-only scaler, canonical splits, checksum check), L=336, scaled space.
- Training data: TRAIN_SERIES_PER_EPOCH random (train window, channel) pairs per epoch, drawn uniformly from
  the stride-1 train windows with ``numpy.random.default_rng([seed, epoch])``. A fixed budget, because all
  stride-1 windows x channels would be 10^7 series per epoch on Traffic.
- Model selection: validation MSE of the point forecast on VAL_SERIES fixed (val window, channel) pairs
  (``default_rng(VAL_SEED)``, identical for every seed and variant of a dataset/horizon), after every
  epoch; the best epoch's trainable weights are restored (epoch 0 = the zero-shot model, recorded but
  not selectable). Fixed published recipe per method, no LR tuning (as for PatchTST).
- LoRA recipe = the 2026-11-06 Traffic experiment (fresh_experiments/train_fcmath_lora_traffic.py):
  r=8, alpha=16, dropout 0.05, target q/v projections, AdamW lr 5e-4 wd 1e-4, cosine over 4 epochs,
  batch 32, grad-norm clip 1.0, 2000 series per epoch. FP32 (the original used fp16 autocast).
- TTM recipe = granite-tsfm few-shot fine-tuning: backbone frozen, AdamW lr 1e-3, OneCycleLR,
  batch 64, up to 50 epochs, patience 10, MSE loss.
- Test: the same metric code as every other run (``foundation.evaluate_forecaster`` ->
  ``StreamingEvaluator``), per-window MSE/MAE saved as ``.wmse.npy``/``.wmae.npy``. ``eval_stride`` is 1
  (all stride-1 windows, like trained models) or ``"H"`` (the zero-shot windows) — chosen per job by
  the estimated cost, see ``make_jobs``.
"""

import argparse
import json
import math
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Dict, List, Optional

import numpy as np
import torch

from srp26.bench import HARNESS_VERSION
from srp26.bench.data import DATASETS, build_bundle
from srp26.bench.env import REPO_ROOT, get_device, provenance, seed_everything
from srp26.bench.foundation import (
    CHRONOS_T5_SAMPLES,
    FOURIER_TOP_K,
    HF_IDS,
    SEQ_LEN,
    TTM_R2_REVISIONS,
    _from_series,
    _to_series,
    evaluate_forecaster,
    stride_h_indices,
)
from srp26.fourier import extract_and_extrapolate_fourier_base_torch

TRAIN_SERIES_PER_EPOCH = 2000
VAL_SERIES = 1024
VAL_SEED = 0
HORIZONS = (96, 192, 336, 720)
SEEDS = (2024, 2025, 2026)
TTM_HORIZON = 96

VARIANTS: Dict[str, Dict[str, object]] = {
    "chronos_t5_lora": {"base": "chronos_t5", "method": "lora", "fourier": False},
    "chronos_t5_lora_fourier": {"base": "chronos_t5", "method": "lora", "fourier": True},
    "chronos_bolt_lora": {"base": "chronos_bolt", "method": "lora", "fourier": False},
    "chronos_bolt_lora_fourier": {"base": "chronos_bolt", "method": "lora", "fourier": True},
    "ttm_ft": {"base": "ttm", "method": "head", "fourier": False},
    # TTM-R2 (context 512, native heads for H 96/192/336/720; same checkpoints as zero-shot ttm_r2)
    "ttm_r2_ft": {"base": "ttm_r2", "method": "head", "fourier": False},
}
RECIPES: Dict[str, Dict[str, object]] = {
    "lora": {"optimizer": "AdamW", "lr": 5e-4, "weight_decay": 1e-4, "scheduler": "cosine(T_max=max_epochs), per epoch",
             "max_epochs": 4, "patience": 4, "batch_size": 32, "grad_clip": 1.0, "precision": "fp32",
             "lora_r": 8, "lora_alpha": 16, "lora_dropout": 0.05, "target_modules": ["q", "v"]},
    "head": {"optimizer": "AdamW", "lr": 1e-3, "weight_decay": 0.0, "scheduler": "OneCycleLR(max_lr=lr), per step",
             "max_epochs": 50, "patience": 10, "batch_size": 64, "grad_clip": None, "precision": "fp32",
             "frozen": "backbone"},
}
SERIES_BATCH = {"chronos_t5": 64, "chronos_bolt": 128, "ttm": 256}


# --------------------------------------------------------------------------
# Sampling (pure functions, unit-tested)
# --------------------------------------------------------------------------


def sample_pairs(n_windows: int, channels: int, n: int, rng: np.random.Generator) -> np.ndarray:
    """``n`` uniform (window, channel) pairs, shape [n, 2]."""
    return np.stack([rng.integers(0, n_windows, n), rng.integers(0, channels, n)], axis=1)


def gather_series(data: np.ndarray, pairs: np.ndarray, seq_len: int, pred_len: int):
    """(x [n, L], y [n, H]) float32 tensors for (window start, channel) pairs of a scaled array."""
    x = np.stack([data[i:i + seq_len, c] for i, c in pairs])
    y = np.stack([data[i + seq_len:i + seq_len + pred_len, c] for i, c in pairs])
    return torch.from_numpy(x.astype(np.float32)), torch.from_numpy(y.astype(np.float32))


def fourier_split(x: torch.Tensor, y: torch.Tensor, pred_len: int):
    """[n, L], [n, H] -> (x_res, y_res, y_base): the base of ``foundation.fourier_decoupled``."""
    _, y_base, x_res = extract_and_extrapolate_fourier_base_torch(x.unsqueeze(-1), pred_len=pred_len, top_k=FOURIER_TOP_K)
    y_base, x_res = y_base.squeeze(-1), x_res.squeeze(-1)
    return x_res, y - y_base, y_base


# --------------------------------------------------------------------------
# Tuners: a trainable foundation model with loss(x, y) and predict(x) on series [n, L] -> [n, H]
# --------------------------------------------------------------------------


class Tuner:
    base: str
    module: torch.nn.Module
    info: Dict[str, object]
    notes: List[str]

    def loss(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    def predict(self, x: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    def trainable_parameters(self) -> List[torch.nn.Parameter]:
        return [p for p in self.module.parameters() if p.requires_grad]

    def trainable_state(self) -> Dict[str, torch.Tensor]:
        return {n: p.detach().clone() for n, p in self.module.named_parameters() if p.requires_grad}

    def load_trainable_state(self, state: Dict[str, torch.Tensor]) -> None:
        with torch.no_grad():
            for n, p in self.module.named_parameters():
                if n in state:
                    p.copy_(state[n])


def apply_lora(model: torch.nn.Module, recipe: Dict[str, object]):
    """LoRA adapters on the target projections, every other weight frozen (``get_peft_model``).

    PEFT checks for weights tied to the input embeddings via ``get_input_embeddings``, which
    ChronosBoltModelForForecasting does not implement; its input embedding table is the standard T5
    ``shared`` embedding (also the encoder/decoder ``embed_tokens``), so it is returned for that check.
    """
    from peft import LoraConfig, get_peft_model

    cfg = LoraConfig(r=recipe["lora_r"], lora_alpha=recipe["lora_alpha"], target_modules=list(recipe["target_modules"]),
                     lora_dropout=recipe["lora_dropout"], bias="none")
    try:
        model.get_input_embeddings()
    except NotImplementedError:
        model.get_input_embeddings = lambda: model.shared
    return get_peft_model(model, cfg)  # injects adapters in place and freezes every other weight


class ChronosT5Tuner(Tuner):
    """Chronos-T5 + LoRA, ported from fresh_experiments/train_fcmath_lora_traffic.py (token cross-entropy loss)."""

    def __init__(self, device: torch.device, horizon: int, recipe: Dict[str, object], hf_id: Optional[str] = None):
        from chronos import ChronosPipeline

        self.base, self.device, self.horizon = "chronos_t5", device, horizon
        hf_id = hf_id or HF_IDS["chronos_t5"]
        self.pipe = ChronosPipeline.from_pretrained(hf_id, device_map=str(device), torch_dtype=torch.float32)
        native = int(self.pipe.model.config.prediction_length)
        # as in the original: labels and generation use the full horizon (no 64-step roll-out)
        self.pipe.tokenizer.config.prediction_length = horizon
        self.pipe.model.config.prediction_length = horizon
        self.module = apply_lora(self.pipe.model.model, recipe)
        self.info = {"hf_id": hf_id, "native_prediction_length": native, "num_samples": CHRONOS_T5_SAMPLES,
                     "point": "median over samples"}
        self.notes = [f"labels and generation use prediction_length=H={horizon} (original LoRA recipe); the zero-shot "
                      f"runs used the native {native}-step roll-out",
                      f"point = median over {CHRONOS_T5_SAMPLES} samples (zero-shot v2 setting; the Nov-6 evaluation used 15)"]

    def loss(self, x, y):
        tok = self.pipe.tokenizer
        input_ids, attention_mask, scale = tok.context_input_transform(x.cpu())
        labels, _ = tok.label_input_transform(y.cpu(), scale)
        out = self.module(input_ids=input_ids.to(self.device), attention_mask=attention_mask.to(self.device),
                          labels=labels.to(self.device))
        return out.loss

    @torch.no_grad()
    def predict(self, x):
        self.module.eval()
        samples = self.pipe.predict(x, prediction_length=self.horizon, num_samples=CHRONOS_T5_SAMPLES,
                                    limit_prediction_length=False)
        return torch.quantile(samples.float(), 0.5, dim=1)


class ChronosBoltTuner(Tuner):
    """Chronos-Bolt + LoRA on the T5 q/v projections, trained with Bolt's own quantile loss."""

    def __init__(self, device: torch.device, horizon: int, recipe: Dict[str, object], hf_id: Optional[str] = None):
        from chronos import ChronosBoltPipeline

        self.base, self.device, self.horizon = "chronos_bolt", device, horizon
        hf_id = hf_id or HF_IDS["chronos_bolt"]
        self.pipe = ChronosBoltPipeline.from_pretrained(hf_id, device_map=str(device), torch_dtype=torch.float32)
        self.native = int(self.pipe.model_prediction_length)
        quantiles = [float(q) for q in self.pipe.quantiles]
        self.q_med = quantiles.index(0.5)
        self.module = apply_lora(self.pipe.model, recipe)
        self.info = {"hf_id": hf_id, "native_prediction_length": self.native, "quantiles": quantiles,
                     "median_index": self.q_med, "point": "0.5 quantile"}
        self.notes = [f"training target = the first min(H, {self.native}) steps (Bolt's output head is "
                      f"{self.native} steps); longer horizons use the pipeline's own roll-out, as zero-shot"]

    def loss(self, x, y):
        out = self.pipe.model(context=x.to(self.device), target=y[:, :self.native].to(self.device))
        return out.loss

    @torch.no_grad()
    def predict(self, x):
        self.module.eval()
        q = self.pipe.predict(x, prediction_length=self.horizon, limit_prediction_length=False)
        return q[:, self.q_med, :].float()


class TTMTuner(Tuner):
    """TTM with the backbone frozen (granite-tsfm few-shot recipe); MSE loss on the forecast."""

    def __init__(self, device: torch.device, horizon: int, recipe: Dict[str, object], hf_id: Optional[str] = None,
                 revision: Optional[str] = None):
        try:
            from tsfm_public import TinyTimeMixerForPrediction
        except ImportError as exc:
            raise RuntimeError("TTM fine-tuning needs the TTM env (envs/ttm).") from exc
        if hf_id is None and horizon != TTM_HORIZON:
            raise ValueError(f"TTM-R1 only supports H={TTM_HORIZON}; pass an hf_id/revision with a longer head.")
        self.base, self.device, self.horizon = "ttm", device, horizon
        hf_id = hf_id or HF_IDS["ttm"]
        kw = {"revision": revision} if revision else {}
        self.module = TinyTimeMixerForPrediction.from_pretrained(hf_id, **kw).to(device)
        self.ctx = int(self.module.config.context_length)
        if int(self.module.config.prediction_length) < horizon:
            raise ValueError(f"{hf_id} predicts {self.module.config.prediction_length} < H={horizon} steps.")
        for p in self.module.backbone.parameters():
            p.requires_grad = False
        self.info = {"hf_id": hf_id, "revision": revision, "context_length": self.ctx, "frozen": "backbone"}
        self.notes = [f"336-step lookback left-padded to {self.ctx} by repeating its first value (as zero-shot)"]

    def _pad(self, x):
        pad = self.ctx - x.shape[1]
        return torch.cat([x[:, :1].repeat(1, pad), x], dim=1) if pad > 0 else x

    def _forward(self, x):
        out = self.module(past_values=self._pad(x).unsqueeze(-1).to(self.device))
        return out.prediction_outputs[:, :self.horizon, 0]

    def loss(self, x, y):
        return (self._forward(x) - y.to(self.device)).pow(2).mean()

    @torch.no_grad()
    def predict(self, x):
        self.module.eval()
        return self._forward(x).float()


def build_tuner(variant: str, device: torch.device, horizon: int, hf_id: Optional[str] = None,
                revision: Optional[str] = None) -> Tuner:
    v = VARIANTS[variant]
    recipe = RECIPES[v["method"]]
    if v["base"] == "chronos_t5":
        return ChronosT5Tuner(device, horizon, recipe, hf_id)
    if v["base"] == "chronos_bolt":
        return ChronosBoltTuner(device, horizon, recipe, hf_id)
    if v["base"] == "ttm_r2":
        if horizon not in TTM_R2_REVISIONS:
            raise ValueError(f"TTM-R2: no context-512 checkpoint for H={horizon}")
        return TTMTuner(device, horizon, recipe, hf_id or HF_IDS["ttm_r2"], revision or TTM_R2_REVISIONS[horizon])
    return TTMTuner(device, horizon, recipe, hf_id, revision)


# --------------------------------------------------------------------------
# Train / evaluate
# --------------------------------------------------------------------------


def predict_series(tuner: Tuner, x: torch.Tensor, batch: int) -> torch.Tensor:
    outs = [tuner.predict(x[i:i + batch]).cpu() for i in range(0, x.shape[0], batch)]
    return torch.cat(outs)


def point_forecast(tuner: Tuner, x: torch.Tensor, fourier: bool, horizon: int, batch: int) -> torch.Tensor:
    """Series [n, L] -> [n, H]; with ``fourier`` the model sees x_res and y_base is added back."""
    if not fourier:
        return predict_series(tuner, x, batch)
    _, y_base, x_res = extract_and_extrapolate_fourier_base_torch(x.unsqueeze(-1), pred_len=horizon, top_k=FOURIER_TOP_K)
    return predict_series(tuner, x_res.squeeze(-1), batch) + y_base.squeeze(-1)


def val_mse(tuner: Tuner, vx, vy, fourier: bool, horizon: int, batch: int, seed: int) -> float:
    devices = [torch.cuda.current_device()] if torch.cuda.is_available() else []
    with torch.random.fork_rng(devices=devices):  # same Chronos-T5 samples every epoch; training RNG untouched
        torch.manual_seed(seed)
        pred = point_forecast(tuner, vx, fourier, horizon, batch)
    return float((pred.double() - vy.double()).pow(2).mean())


def fit(tuner: Tuner, train_data: np.ndarray, n_train_windows: int, channels: int, vx, vy, fourier: bool,
        horizon: int, recipe: Dict[str, object], seed: int, series_per_epoch: int, max_epochs: int, batch_eval: int):
    params = tuner.trainable_parameters()
    opt = torch.optim.AdamW(params, lr=recipe["lr"], weight_decay=recipe["weight_decay"])
    bs = int(recipe["batch_size"])
    steps = math.ceil(series_per_epoch / bs)
    if recipe["scheduler"].startswith("OneCycle"):
        sched, per_step = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=recipe["lr"], epochs=max_epochs,
                                                              steps_per_epoch=steps), True
    else:
        sched, per_step = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max_epochs), False
    val0 = val_mse(tuner, vx, vy, fourier, horizon, batch_eval, seed)
    curve, best, best_state, best_epoch, bad, train_losses = [], float("inf"), None, 0, 0, []
    t0 = time.time()
    epoch = 0
    for epoch in range(1, max_epochs + 1):
        tuner.module.train()
        x, y = gather_series(train_data, sample_pairs(n_train_windows, channels, series_per_epoch,
                                                     np.random.default_rng([seed, epoch])), SEQ_LEN, horizon)
        if fourier:
            x, y, _ = fourier_split(x, y, horizon)
        run = 0.0
        for s in range(steps):
            xb, yb = x[s * bs:(s + 1) * bs], y[s * bs:(s + 1) * bs]
            if len(xb) == 0:
                break
            opt.zero_grad(set_to_none=True)
            loss = tuner.loss(xb, yb)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Non-finite fine-tuning loss at epoch {epoch}.")
            loss.backward()
            if recipe["grad_clip"]:
                torch.nn.utils.clip_grad_norm_(params, max_norm=recipe["grad_clip"])
            opt.step()
            if per_step:
                sched.step()
            run += loss.item()
        if not per_step:
            sched.step()
        train_losses.append(round(run / steps, 6))
        v = val_mse(tuner, vx, vy, fourier, horizon, batch_eval, seed)
        curve.append(round(v, 6))
        if v < best:
            best, best_epoch, bad, best_state = v, epoch, 0, tuner.trainable_state()
        else:
            bad += 1
            if bad >= recipe["patience"]:
                break
    if best_state is not None:
        tuner.load_trainable_state(best_state)
    return {"epochs_run": epoch, "best_epoch": best_epoch, "train_time_sec": round(time.time() - t0, 2),
            "val_mse": best, "val_mse_zero_shot": val0, "val_curve": curve, "train_loss_curve": train_losses}


def result_path(root: Path, dataset: str, horizon: int, variant: str, seed: int) -> Path:
    return root / "finetune" / dataset / f"H{horizon}" / variant / f"s{seed}.json"


def eval_indices(n_test: int, horizon: int, eval_stride, max_windows: Optional[int]) -> np.ndarray:
    idx = np.arange(n_test, dtype=np.int64) if eval_stride in (1, "1") else stride_h_indices(n_test, horizon)
    return idx[:max_windows] if max_windows else idx


def run_one(set_label: str, dataset: str, horizon: int, variant: str, seed: int = 2024, eval_stride=1,
            max_windows: Optional[int] = None, series_per_epoch: Optional[int] = None,
            max_epochs: Optional[int] = None, val_series: Optional[int] = None, hf_id: Optional[str] = None,
            revision: Optional[str] = None, out_root: Optional[Path] = None) -> Optional[Path]:
    if variant not in VARIANTS:
        raise ValueError(f"Unknown variant '{variant}'. Known: {list(VARIANTS)}")
    v = VARIANTS[variant]
    recipe = dict(RECIPES[v["method"]])
    smoke = any(a is not None for a in (max_windows, series_per_epoch, max_epochs, val_series))
    series_per_epoch = series_per_epoch or TRAIN_SERIES_PER_EPOCH
    max_epochs = max_epochs or int(recipe["max_epochs"])
    out_root = out_root or REPO_ROOT / "results" / "v2" / set_label
    path = result_path(out_root, dataset, horizon, variant, seed)
    if path.exists():
        print(f"[skip] {path.relative_to(out_root)} exists")
        return path

    t0 = time.time()
    device = get_device()
    bundle = build_bundle(dataset, SEQ_LEN, horizon, batch_size=32, generator=seed_everything(seed))
    spec = bundle.spec
    train_ds, val_ds, test_ds = (bundle.train_loader.dataset, bundle.val_loader.dataset, bundle.test_loader.dataset)
    vx, vy = gather_series(val_ds.data, sample_pairs(len(val_ds), spec.channels, val_series or VAL_SERIES,
                                                     np.random.default_rng(VAL_SEED)), SEQ_LEN, horizon)
    seed_everything(seed)  # LoRA initialisation
    tuner = build_tuner(variant, device, horizon, hf_id, revision)
    batch = SERIES_BATCH[v["base"]]
    n_trainable = int(sum(p.numel() for p in tuner.trainable_parameters()))
    n_total = int(sum(p.numel() for p in tuner.module.parameters()))
    train = fit(tuner, train_ds.data, len(train_ds), spec.channels, vx, vy, v["fourier"], horizon, recipe, seed,
                series_per_epoch, max_epochs, batch)
    if hasattr(tuner.module, "merge_adapter"):
        tuner.module.merge_adapter()  # fold the selected LoRA weights in for the test pass (same function, faster)

    def forecast(x: torch.Tensor) -> torch.Tensor:  # [B, L, C] -> [B, H, C]
        b, _, c = x.shape
        return _from_series(point_forecast(tuner, _to_series(x), v["fourier"], horizon, batch), b, c)

    indices = eval_indices(len(test_ds), horizon, eval_stride, max_windows)
    seed_everything(seed)
    t_inf = time.time()
    metrics, wmse, wmae = evaluate_forecaster(forecast, test_ds, indices, horizon, spec.dt_hours,
                                              spec.daily_period, spec.channels)
    inference_sec = time.time() - t_inf

    notes = list(tuner.notes) + [
        f"fine-tuning data: {series_per_epoch} random (train window, channel) series per epoch, "
        f"rng=default_rng([seed, epoch]); validation: {len(vx)} fixed (val window, channel) series, "
        f"rng=default_rng({VAL_SEED}); best epoch restored (epoch 0 = zero-shot, not selectable)"]
    if v["fourier"]:
        notes.append(f"Fourier residual: trained on (x - x_base, y - y_base) and predicts model(x_res) + y_base with "
                     f"the top-{FOURIER_TOP_K} rFFT base of the zero-shot decoupled runs")
    if smoke:
        notes.append("SMOKE RUN: reduced budget, not a result")
    stride_val = 1 if eval_stride in (1, "1") else horizon
    record = {
        "harness_version": HARNESS_VERSION,
        "set": set_label, "phase": "finetune", "dataset": dataset, "pred_len": horizon, "seq_len": SEQ_LEN,
        "model": variant, "base_model": v["base"], "method": v["method"], "fourier": v["fourier"], "seed": seed,
        "hparams": {**recipe, "series_per_epoch": series_per_epoch, "max_epochs": max_epochs,
                    "val_series": len(vx), "val_seed": VAL_SEED, "tune_lr": False},
        "model_info": {**tuner.info, "trainable_params": n_trainable, "total_params": n_total},
        "model_notes": notes, "params": n_trainable,
        "split": bundle.split, "dataset_sha256": bundle.sha256,
        **train,
        "eval_windows": {"rule": "all stride-1 test windows" if stride_val == 1 else
                         "non-overlapping test windows, stride = H, from test window 0 (the zero-shot windows)",
                         "stride": stride_val, "n": int(len(indices)), "n_test_stride1": len(test_ds),
                         "max_windows": max_windows, "indices": None if stride_val == 1 and not max_windows
                         else indices.tolist()},
        "metrics": metrics, "seasonal_naive_period": spec.daily_period,
        "window_hours": horizon * spec.dt_hours,
        "daily_cycle_resolvable": horizon * spec.dt_hours >= 24.0,
        "inference_time_sec": round(inference_sec, 2),
        "wall_time_sec": round(time.time() - t0, 2),
        "peak_gpu_mem_gb": round(torch.cuda.max_memory_allocated() / 2 ** 30, 2) if torch.cuda.is_available() else None,
        "provenance": provenance(device),
        "finished_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path.with_suffix(".wmse.npy"), wmse.astype(np.float32))
    np.save(path.with_suffix(".wmae.npy"), wmae.astype(np.float32))
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(record, indent=1))
    tmp.replace(path)
    print(f"[done] finetune {dataset} H{horizon} {variant} s{seed} best_epoch={train['best_epoch']} "
          f"val={train['val_mse']:.4f} (zero-shot {train['val_mse_zero_shot']:.4f}) test={metrics['mse']:.4f} "
          f"windows={len(indices)} ({record['wall_time_sec']}s)")
    return path


def run_job(set_label: str, job: Dict) -> Optional[Path]:
    return run_one(set_label, job["dataset"], job["horizon"], job["variant"], job.get("seed", 2024),
                   job.get("eval_stride", 1), job.get("max_windows"), hf_id=job.get("hf_id"),
                   revision=job.get("revision"))


# --------------------------------------------------------------------------
# Job lists
# --------------------------------------------------------------------------

BIG = ("electricity", "traffic", "solar")
EVAL_BUDGET_SEC = 3 * 3600  # stride-1 test evaluation allowed if estimated below this (one run, RTX PRO 6000)
FP32_FACTOR = 2.0  # zero-shot Chronos ran in bf16; fine-tuned models are evaluated in fp32


def estimate_eval_sec(zero_shot_root: Path, dataset: str, horizon: int, base: str, fourier: bool) -> Optional[float]:
    """Stride-1 test time from the zero-shot stride-H result of the same base model (RTX PRO 6000)."""
    h = horizon if base != "ttm" else TTM_HORIZON
    p = zero_shot_root / "foundation" / dataset / f"H{h}" / (base + ("_fourier" if fourier else "")) / "s2024.json"
    if not p.exists():
        return None
    r = json.loads(p.read_text())
    ew = r["eval_windows"]
    factor = FP32_FACTOR if r.get("model_info", {}).get("precision") == "bf16" else 1.0
    return r["inference_time_sec"] * ew["n_test_stride1"] / ew["n"] * factor


def make_jobs(zero_shot_root: Path, out_dir: Path) -> Dict[str, List[Dict]]:
    lists: Dict[str, List[Dict]] = {"6000": [], "2070": [], "ttm": []}
    for variant, v in VARIANTS.items():
        for dataset in DATASETS:
            horizons = (TTM_HORIZON,) if v["base"] == "ttm" else HORIZONS
            for h in horizons:
                est = estimate_eval_sec(zero_shot_root, dataset, h, v["base"], v["fourier"])
                stride = 1 if est is not None and est <= EVAL_BUDGET_SEC else "H"
                if v["base"] == "ttm_r2":  # no zero-shot R2 timings yet; TTM is ~1M params, stride-1 eval is cheap
                    stride = 1
                for seed in SEEDS:
                    job = {"phase": "finetune", "dataset": dataset, "horizon": h, "variant": variant, "seed": seed,
                           "eval_stride": stride, "est_stride1_eval_sec": None if est is None else round(est)}
                    key = "ttm" if str(v["base"]).startswith("ttm") else ("6000" if dataset in BIG else "2070")
                    lists[key].append(job)
    out_dir.mkdir(parents=True, exist_ok=True)
    for key, jobs in lists.items():
        p = out_dir / f"jobs_stage3_finetune_{key}.jsonl"
        p.write_text("".join(json.dumps(j) + "\n" for j in jobs))
        print(f"{p}: {len(jobs)} jobs, stride-1 eval for {sum(j['eval_stride'] == 1 for j in jobs)}")
    return lists


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--set")
    p.add_argument("--dataset")
    p.add_argument("--horizon", type=int)
    p.add_argument("--variant", choices=list(VARIANTS))
    p.add_argument("--seed", type=int, default=2024)
    p.add_argument("--eval-stride", default="1", help="1 (all stride-1 test windows) or H (zero-shot windows)")
    p.add_argument("--max-windows", type=int, help="Smoke only: first N evaluation windows.")
    p.add_argument("--series-per-epoch", type=int, help="Smoke only.")
    p.add_argument("--max-epochs", type=int, help="Smoke only.")
    p.add_argument("--val-series", type=int, help="Smoke only.")
    p.add_argument("--hf-id")
    p.add_argument("--revision")
    p.add_argument("--jobs", help="JSONL job list (phase=finetune entries).")
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--n-shards", type=int, default=1)
    p.add_argument("--make-jobs", action="store_true")
    p.add_argument("--zero-shot-root", default=str(REPO_ROOT / "results" / "v2" / "bigmama"))
    p.add_argument("--out-dir", default=str(REPO_ROOT / "configs" / "v2"))
    a = p.parse_args()
    if a.make_jobs:
        make_jobs(Path(a.zero_shot_root), Path(a.out_dir))
        return
    if not a.set:
        p.error("--set is required")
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
            finally:
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
        print(f"shard {a.shard} finished, failures={failures}")
        raise SystemExit(1 if failures else 0)
    if not (a.dataset and a.horizon and a.variant):
        p.error("--dataset, --horizon and --variant are required without --jobs")
    run_one(a.set, a.dataset, a.horizon, a.variant, a.seed, a.eval_stride, a.max_windows, a.series_per_epoch,
            a.max_epochs, a.val_series, a.hf_id, a.revision)


if __name__ == "__main__":
    main()
