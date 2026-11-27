"""Seven earlier SRP26 models ported into the v2 harness (same data, trainer, LR grid, seeds, metrics).

Sources (ported faithfully, architecture and hyper-parameters unchanged):

* ``fresh_experiments/models.py`` (Nov 2026 experiments, configs from ``run_experiments.py``,
  ``run_patch_experiment.py``, ``run_ftq_experiment.py`` and ``train_lightning.py``):
    - ``fourier_attn``        TwoStageFourierAttentionNet      (d_model 64, 4 heads, 2 layers, dropout 0.1)
    - ``fourier_patch_attn``  TwoStageFourierPatchAttentionNet (patch 16/8, d_model 64, 4 heads, 2 layers, dropout 0.2)
    - ``ftq_net``             TwoStageFourierCrossAttentionNet = "TwoStageFourierTQNet" / FTQ-Net
                              (4 heads, d_mlp 128, dropout 0.1)
    - ``tqnet``               GenuineTQNet (d_model 64, 4 heads, d_mlp 128, dropout 0.1)
* ``models/baselines.py`` (Sept 2026 spectral track, ``cluster/experiment.py``):
    - ``freq_dlinear``        FreqEnhancedDLinear    (individual DLinear + per-channel rFFT projection, sigmoid gate)
    - ``wavelet_dlinear``     WaveletEnhancedDLinear (individual DLinear + per-channel Haar level-1 projection)
    - ``freq_mlp``            FreqMLP (Linear(L,128) -> ReLU -> Linear(128,H), shared over channels). Despite its
                              name it contains no frequency transform; it was defined but never run before.

Changes relative to the sources, all of them numerically equivalent or protocol-level (tested in
``tests/test_bench_extra_models.py``):

1. ``nn.MultiheadAttention`` is called with ``need_weights=False``. The outputs are identical; the
   original call additionally materialised the head-averaged attention matrix, which for TQNet on
   Traffic (B*C = 27,584 rows, 720 x 336 scores) alone needs > 100 GB.
2. TQNet processes its channel-independent rows (B*C) in chunks, with activation checkpointing in
   training when there is more than one chunk. Every row is independent and ``checkpoint`` restores the
   RNG state, so outputs and gradients are the same; only peak memory changes.
3. The per-channel ``nn.ModuleList`` of ``nn.Linear`` layers in the Sept models (one layer per channel,
   evaluated in a Python loop) is replaced by one batched weight ``[C, out, in]`` with the same
   per-channel parameterisation and the same initial distribution (PyTorch ``nn.Linear`` default).
4. Sept models were run without input normalisation. In v2 every trained model except PatchTST uses
   RevIN, including v2's own ``dlinear``; for a fair comparison the three Sept models get the same
   parameter-free RevIN wrapper (``srp26.models_lite.RevIN``). The Nov models keep their own RevIN
   (affine for the two-stage nets, parameter-free for TQNet), exactly as in the source.
5. TQNet's period ``W`` is the dataset's CycleNet-paper cycle length (``spec.cycle_len``), the period
   the TQNet paper uses and the one ``cyclenet_fixed`` uses; the Nov run used W=24 on hourly data.
"""

import math
from typing import Dict, Tuple

import pywt
import ptwt
import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint

from srp26.models_lite import RevIN as RevINFree

EXTRA_TRAINED = ["fourier_attn", "fourier_patch_attn", "ftq_net", "tqnet",
                 "freq_dlinear", "wavelet_dlinear", "freq_mlp"]
DISPLAY_NAMES = {"fourier_attn": "Fourier-Attn", "fourier_patch_attn": "Fourier-PatchAttn", "ftq_net": "FTQ-Net",
                 "tqnet": "TQNet", "freq_dlinear": "Freq-DLinear", "wavelet_dlinear": "Wavelet-DLinear",
                 "freq_mlp": "FreqMLP"}
SOURCES = {
    "fourier_attn": "fresh_experiments/models.py:TwoStageFourierAttentionNet",
    "fourier_patch_attn": "fresh_experiments/models.py:TwoStageFourierPatchAttentionNet",
    "ftq_net": "fresh_experiments/models.py:TwoStageFourierCrossAttentionNet (alias TwoStageFourierTQNet)",
    "tqnet": "fresh_experiments/models.py:GenuineTQNet",
    "freq_dlinear": "models/baselines.py:FreqEnhancedDLinear",
    "wavelet_dlinear": "models/baselines.py:WaveletEnhancedDLinear",
    "freq_mlp": "models/baselines.py:FreqMLP",
}


# ==========================================================================
# Nov 2026 two-stage models and TQNet (fresh_experiments/models.py)
# ==========================================================================


class RevIN(nn.Module):
    """RevIN exactly as in fresh_experiments/models.py (affine optional; denorm divides by weight + eps)."""

    def __init__(self, num_features: int, eps: float = 1e-5, affine: bool = False):
        super().__init__()
        self.num_features = num_features
        self.eps = eps
        self.affine = affine
        if self.affine:
            self.affine_weight = nn.Parameter(torch.ones(1, 1, num_features))
            self.affine_bias = nn.Parameter(torch.zeros(1, 1, num_features))

    def forward(self, x: torch.Tensor, mode: str):
        if mode == "norm":
            self.mean = torch.mean(x, dim=1, keepdim=True).detach()
            self.stdev = torch.sqrt(torch.var(x, dim=1, keepdim=True, unbiased=False) + self.eps).detach()
            x = (x - self.mean) / self.stdev
            if self.affine:
                x = x * self.affine_weight + self.affine_bias
            return x
        if mode == "denorm":
            if self.affine:
                x = (x - self.affine_bias) / (self.affine_weight + self.eps)
            return x * self.stdev + self.mean
        raise ValueError(f"Unknown RevIN mode: {mode}")


class FourierBaseForecaster(nn.Module):
    """Stage 1: gated in-sample rFFT reconstruction + per-channel complex spectral projection L -> H."""

    def __init__(self, seq_len: int, pred_len: int, channels: int):
        super().__init__()
        self.seq_len = seq_len
        self.pred_len = pred_len
        self.channels = channels
        self.in_freqs = seq_len // 2 + 1
        self.out_freqs = pred_len // 2 + 1
        self.spec_proj_real = nn.Parameter(torch.Tensor(channels, self.in_freqs, self.out_freqs))
        self.spec_proj_imag = nn.Parameter(torch.Tensor(channels, self.in_freqs, self.out_freqs))
        self.spectral_filter = nn.Parameter(torch.ones(channels, self.in_freqs))
        nn.init.kaiming_uniform_(self.spec_proj_real, a=math.sqrt(5))
        nn.init.kaiming_uniform_(self.spec_proj_imag, a=math.sqrt(5))

    def forward(self, x: torch.Tensor):
        orig_dtype = x.dtype
        with torch.autocast(device_type=x.device.type, enabled=False):
            x_f32 = x.float().permute(0, 2, 1)
            x_fft = torch.fft.rfft(x_f32, dim=-1)
            gate = torch.sigmoid(self.spectral_filter.float()).unsqueeze(0)
            x_base_fft = x_fft * gate
            x_base = torch.fft.irfft(x_base_fft, n=self.seq_len, dim=-1).permute(0, 2, 1)
            x_real, x_imag = x_base_fft.real, x_base_fft.imag
            y_real = torch.einsum("bcf,cfo->bco", x_real, self.spec_proj_real.float()) - \
                torch.einsum("bcf,cfo->bco", x_imag, self.spec_proj_imag.float())
            y_imag = torch.einsum("bcf,cfo->bco", x_real, self.spec_proj_imag.float()) + \
                torch.einsum("bcf,cfo->bco", x_imag, self.spec_proj_real.float())
            y_base = torch.fft.irfft(torch.complex(y_real, y_imag), n=self.pred_len, dim=-1).permute(0, 2, 1)
        return x_base.to(orig_dtype), y_base.to(orig_dtype)


class ResidualAttentionBlock(nn.Module):
    """Pre-LN multi-head self-attention block."""

    def __init__(self, d_model: int, n_heads: int = 4, d_ff: int = 256, dropout: float = 0.1):
        super().__init__()
        self.mha = nn.MultiheadAttention(embed_dim=d_model, num_heads=n_heads, dropout=dropout, batch_first=True)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(nn.Linear(d_model, d_ff), nn.GELU(), nn.Dropout(dropout),
                                 nn.Linear(d_ff, d_model), nn.Dropout(dropout))
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor):
        x_norm = self.norm1(x)
        attn_out, _ = self.mha(x_norm, x_norm, x_norm, need_weights=False)
        x = x + self.dropout(attn_out)
        return x + self.dropout(self.ffn(self.norm2(x)))


class ResidualAttentionForecaster(nn.Module):
    """Stage 2 of Fourier-Attn: time steps as tokens (channels projected to d_model), L -> H head."""

    def __init__(self, seq_len: int, pred_len: int, channels: int, d_model: int = 64, n_heads: int = 4,
                 num_layers: int = 2, d_ff: int = 128, dropout: float = 0.1):
        super().__init__()
        self.seq_len, self.pred_len, self.channels = seq_len, pred_len, channels
        self.input_proj = nn.Linear(channels, d_model)
        self.pos_emb = nn.Parameter(torch.zeros(1, seq_len, d_model))
        nn.init.trunc_normal_(self.pos_emb, std=0.02)
        self.blocks = nn.ModuleList([ResidualAttentionBlock(d_model, n_heads, d_ff, dropout)
                                     for _ in range(num_layers)])
        self.temporal_head = nn.Linear(seq_len, pred_len)
        self.output_proj = nn.Linear(d_model, channels)

    def forward(self, x_res: torch.Tensor):
        tokens = self.input_proj(x_res) + self.pos_emb
        for blk in self.blocks:
            tokens = blk(tokens)
        tokens_h = self.temporal_head(tokens.permute(0, 2, 1)).permute(0, 2, 1)
        return self.output_proj(tokens_h)


class TwoStageFourierAttentionNet(nn.Module):
    def __init__(self, seq_len: int, pred_len: int, channels: int, d_model: int = 64, n_heads: int = 4,
                 num_layers: int = 2, dropout: float = 0.1):
        super().__init__()
        self.revin = RevIN(channels, affine=True)
        self.fourier_base = FourierBaseForecaster(seq_len, pred_len, channels)
        self.residual_attention = ResidualAttentionForecaster(seq_len, pred_len, channels, d_model=d_model,
                                                              n_heads=n_heads, num_layers=num_layers, dropout=dropout)

    def forward(self, x: torch.Tensor, cyc=None):
        x = self.revin(x, "norm")
        x_base, y_base = self.fourier_base(x)
        y = y_base + self.residual_attention(x - x_base)
        return self.revin(y, "denorm")


class PatchResidualAttentionForecaster(nn.Module):
    """Stage 2 of Fourier-PatchAttn: channel-independent PatchTST-style encoder on the residual."""

    def __init__(self, seq_len: int, pred_len: int, channels: int, patch_len: int = 16, stride: int = 8,
                 d_model: int = 64, n_heads: int = 4, num_layers: int = 2, d_ff: int = 128, dropout: float = 0.2):
        super().__init__()
        self.seq_len, self.pred_len, self.channels = seq_len, pred_len, channels
        self.patch_len, self.stride, self.d_model = patch_len, stride, d_model
        self.padding_len = patch_len - stride
        self.num_patches = (seq_len + self.padding_len - patch_len) // stride + 1
        self.patch_embed = nn.Linear(patch_len, d_model)
        self.pos_emb = nn.Parameter(torch.zeros(1, self.num_patches, d_model))
        nn.init.trunc_normal_(self.pos_emb, std=0.02)
        self.dropout = nn.Dropout(dropout)
        self.blocks = nn.ModuleList([ResidualAttentionBlock(d_model, n_heads, d_ff, dropout)
                                     for _ in range(num_layers)])
        self.head = nn.Linear(self.num_patches * d_model, pred_len)

    def forward(self, x_res: torch.Tensor):
        B, L, C = x_res.shape
        x_ci = x_res.permute(0, 2, 1).reshape(B * C, L)
        if self.padding_len > 0:
            x_ci = torch.cat([x_ci, x_ci[:, -1:].repeat(1, self.padding_len)], dim=-1)
        patches = x_ci.unfold(dimension=-1, size=self.patch_len, step=self.stride)
        tokens = self.dropout(self.patch_embed(patches) + self.pos_emb)
        for blk in self.blocks:
            tokens = blk(tokens)
        y_ci = self.head(tokens.reshape(B * C, -1))
        return y_ci.reshape(B, C, self.pred_len).permute(0, 2, 1)


class TwoStageFourierPatchAttentionNet(nn.Module):
    def __init__(self, seq_len: int, pred_len: int, channels: int, patch_len: int = 16, stride: int = 8,
                 d_model: int = 64, n_heads: int = 4, num_layers: int = 2, dropout: float = 0.2):
        super().__init__()
        self.revin = RevIN(channels, affine=True)
        self.fourier_base = FourierBaseForecaster(seq_len, pred_len, channels)
        self.residual_patch_attention = PatchResidualAttentionForecaster(
            seq_len, pred_len, channels, patch_len=patch_len, stride=stride, d_model=d_model,
            n_heads=n_heads, num_layers=num_layers, dropout=dropout)

    def forward(self, x: torch.Tensor, cyc=None):
        x = self.revin(x, "norm")
        x_base, y_base = self.fourier_base(x)
        y = y_base + self.residual_patch_attention(x - x_base)
        return self.revin(y, "denorm")


class FourierCrossChannelTQAttention(nn.Module):
    """FTQ-Net stage 2: C x C cross-channel attention, Q from X_base, K/V from X_res, then L -> H MLP."""

    def __init__(self, seq_len: int, pred_len: int, channels: int, n_heads: int = 4, d_mlp: int = 128,
                 dropout: float = 0.1):
        super().__init__()
        self.seq_len, self.pred_len, self.channels = seq_len, pred_len, channels
        self.n_heads = n_heads
        self.d_k = seq_len // n_heads
        self.w_q = nn.Linear(seq_len, seq_len)
        self.w_k = nn.Linear(seq_len, seq_len)
        self.w_v = nn.Linear(seq_len, seq_len)
        self.w_o = nn.Linear(seq_len, seq_len)
        self.dropout = nn.Dropout(dropout)
        self.norm = nn.LayerNorm(seq_len)
        self.mlp = nn.Sequential(nn.Linear(seq_len, d_mlp), nn.GELU(), nn.Dropout(dropout), nn.Linear(d_mlp, pred_len))

    def forward(self, x_base: torch.Tensor, x_res: torch.Tensor):
        B, L, C = x_res.shape
        q_in, k_in = x_base.permute(0, 2, 1), x_res.permute(0, 2, 1)
        Q = self.w_q(q_in).reshape(B, C, self.n_heads, self.d_k).permute(0, 2, 1, 3)
        K = self.w_k(k_in).reshape(B, C, self.n_heads, self.d_k).permute(0, 2, 1, 3)
        V = self.w_v(k_in).reshape(B, C, self.n_heads, self.d_k).permute(0, 2, 1, 3)
        attn = self.dropout(torch.softmax(torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(self.d_k), dim=-1))
        out = torch.matmul(attn, V).permute(0, 2, 1, 3).reshape(B, C, L)
        out = self.norm(self.w_o(out) + k_in)
        return self.mlp(out).permute(0, 2, 1)


class TwoStageFourierCrossAttentionNet(nn.Module):
    def __init__(self, seq_len: int, pred_len: int, channels: int, n_heads: int = 4, d_mlp: int = 128,
                 dropout: float = 0.1):
        super().__init__()
        self.revin = RevIN(channels, affine=True)
        self.fourier_base = FourierBaseForecaster(seq_len, pred_len, channels)
        self.cross_attention = FourierCrossChannelTQAttention(seq_len, pred_len, channels, n_heads=n_heads,
                                                              d_mlp=d_mlp, dropout=dropout)

    def forward(self, x: torch.Tensor, cyc=None):
        x = self.revin(x, "norm")
        x_base, y_base = self.fourier_base(x)
        y = y_base + self.cross_attention(x_base, x - x_base)
        return self.revin(y, "denorm")


class GenuineTQNet(nn.Module):
    """TQNet (Lin et al., ICML 2025) as implemented in fresh_experiments/models.py.

    Rows (one per sample and channel) are independent, so they are processed in chunks of at most
    ``max_rows``; in training with more than one chunk each chunk is checkpointed (exact, lower memory).
    """

    max_rows: int = 2048  # ~6 GB of training activations per chunk at H=720 (fits an RTX 2070)

    def __init__(self, seq_len: int, pred_len: int, channels: int, period_w: int = 24, d_model: int = 64,
                 n_heads: int = 4, d_mlp: int = 128, dropout: float = 0.1):
        super().__init__()
        self.seq_len, self.pred_len, self.channels = seq_len, pred_len, channels
        self.period_w, self.d_model, self.n_heads = period_w, d_model, n_heads
        self.revin = RevIN(channels, affine=False)
        self.theta_tq = nn.Parameter(torch.zeros(channels, period_w), requires_grad=True)
        nn.init.zeros_(self.theta_tq)
        self.proj_q = nn.Linear(1, d_model)
        self.proj_k = nn.Linear(1, d_model)
        self.proj_v = nn.Linear(1, d_model)
        self.mha = nn.MultiheadAttention(embed_dim=d_model, num_heads=n_heads, dropout=dropout, batch_first=True)
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Sequential(nn.Linear(d_model, d_mlp), nn.GELU(), nn.Dropout(dropout), nn.Linear(d_mlp, 1))
        self.temporal_shortcut = nn.Linear(seq_len, pred_len)

    def _rows(self, q_rows: torch.Tensor, x_rows: torch.Tensor) -> torch.Tensor:
        """q_rows [N, H], x_rows [N, L] -> attention output per row [N, H]."""
        q_tokens = self.proj_q(q_rows.unsqueeze(-1))
        k_tokens = self.proj_k(x_rows.unsqueeze(-1))
        v_tokens = self.proj_v(x_rows.unsqueeze(-1))
        attn_out, _ = self.mha(q_tokens, k_tokens, v_tokens, need_weights=False)
        attn_out = self.norm(attn_out + q_tokens)
        return self.head(attn_out).squeeze(-1)

    def forward(self, x: torch.Tensor, cycle_index: torch.Tensor = None):
        B, L, C = x.shape
        device = x.device
        x_norm = self.revin(x, "norm")
        cycle_index = torch.zeros(B, dtype=torch.long, device=device) if cycle_index is None else cycle_index.to(device)
        h_offsets = torch.arange(self.pred_len, device=device).unsqueeze(0)
        gather_indices = (cycle_index.unsqueeze(1) + self.seq_len + h_offsets) % self.period_w
        q_periodic = self.theta_tq[:, gather_indices].permute(1, 0, 2)  # [B, C, H]
        q_rows = q_periodic.reshape(B * C, self.pred_len)
        x_rows = x_norm.permute(0, 2, 1).reshape(B * C, L)
        n = q_rows.shape[0]
        if n <= self.max_rows:
            out = self._rows(q_rows, x_rows)
        else:
            use_ckpt = self.training and torch.is_grad_enabled()
            parts = []
            for i in range(0, n, self.max_rows):
                q_i, x_i = q_rows[i:i + self.max_rows], x_rows[i:i + self.max_rows]
                parts.append(checkpoint(self._rows, q_i, x_i, use_reentrant=False) if use_ckpt else self._rows(q_i, x_i))
            out = torch.cat(parts, dim=0)
        out = out.reshape(B, C, self.pred_len).permute(0, 2, 1)
        shortcut = self.temporal_shortcut(x_norm.permute(0, 2, 1)).permute(0, 2, 1)
        return self.revin(out + shortcut, "denorm")


# ==========================================================================
# Sept 2026 spectral baselines (models/baselines.py), per-channel layers batched
# ==========================================================================


class ChannelLinear(nn.Module):
    """C independent ``nn.Linear(in, out)`` layers as one batched weight; x [B, C, in] -> [B, C, out].

    Same parameterisation and initial distribution as a ``ModuleList`` of ``nn.Linear``.
    """

    def __init__(self, channels: int, in_features: int, out_features: int):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(channels, out_features, in_features))
        self.bias = nn.Parameter(torch.empty(channels, out_features))
        bound = 1.0 / math.sqrt(in_features)  # nn.Linear default: kaiming_uniform(a=sqrt 5) == U(+-1/sqrt(in))
        nn.init.uniform_(self.weight, -bound, bound)
        nn.init.uniform_(self.bias, -bound, bound)

    @torch.no_grad()
    def load_from_linears(self, linears) -> None:
        self.weight.copy_(torch.stack([l.weight for l in linears]))
        self.bias.copy_(torch.stack([l.bias for l in linears]))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.einsum("bci,coi->bco", x, self.weight) + self.bias


class MovingAvg(nn.Module):
    def __init__(self, kernel_size: int, stride: int):
        super().__init__()
        self.kernel_size = kernel_size
        self.avg = nn.AvgPool1d(kernel_size=kernel_size, stride=stride, padding=0)

    def forward(self, x):
        front = x[:, 0:1, :].repeat(1, (self.kernel_size - 1) // 2, 1)
        back = x[:, -1:, :].repeat(1, self.kernel_size // 2, 1)
        x = torch.cat([front, x, back], dim=1)
        return self.avg(x.permute(0, 2, 1)).permute(0, 2, 1)


class DLinearIndividual(nn.Module):
    """models/baselines.py DLinear: moving average 25, separate L -> H layers per channel."""

    def __init__(self, seq_len: int, pred_len: int, channels: int):
        super().__init__()
        self.moving_avg = MovingAvg(25, stride=1)
        self.Linear_Seasonal = ChannelLinear(channels, seq_len, pred_len)
        self.Linear_Trend = ChannelLinear(channels, seq_len, pred_len)

    def forward(self, x):
        trend = self.moving_avg(x)
        seasonal = x - trend
        s = self.Linear_Seasonal(seasonal.permute(0, 2, 1))
        t = self.Linear_Trend(trend.permute(0, 2, 1))
        return (s + t).permute(0, 2, 1)


class SpectralProjectionBranch(nn.Module):
    """rFFT -> separate real/imag linear maps per channel (in_freqs -> out_freqs) -> irFFT."""

    def __init__(self, seq_len: int, pred_len: int, channels: int):
        super().__init__()
        self.seq_len, self.pred_len = seq_len, pred_len
        self.Spectral_Linear_Real = ChannelLinear(channels, seq_len // 2 + 1, pred_len // 2 + 1)
        self.Spectral_Linear_Imag = ChannelLinear(channels, seq_len // 2 + 1, pred_len // 2 + 1)

    def forward(self, x):
        x_freq = torch.fft.rfft(x.permute(0, 2, 1), dim=-1)
        y_freq = torch.complex(self.Spectral_Linear_Real(x_freq.real), self.Spectral_Linear_Imag(x_freq.imag))
        return torch.fft.irfft(y_freq, n=self.pred_len, dim=-1).permute(0, 2, 1)


class FreqEnhancedDLinear(nn.Module):
    def __init__(self, seq_len: int, pred_len: int, channels: int):
        super().__init__()
        self.time_backbone = DLinearIndividual(seq_len, pred_len, channels)
        self.spectral_backbone = SpectralProjectionBranch(seq_len, pred_len, channels)
        self.alpha_raw = nn.Parameter(torch.tensor(0.0))

    def forward(self, x):
        alpha = torch.sigmoid(self.alpha_raw)
        return (1.0 - alpha) * self.time_backbone(x) + alpha * self.spectral_backbone(x)


class WaveletProjectionBranch(nn.Module):
    """Haar level-1 DWT -> per-channel linear map on each coefficient array -> inverse DWT -> L -> H per channel."""

    max_rows: int = 32768  # ptwt maps batch*channels onto a CUDA grid dimension; chunking is exact

    def __init__(self, seq_len: int, pred_len: int, channels: int, wavelet: str = "haar", level: int = 1):
        super().__init__()
        self.seq_len, self.pred_len, self.channels = seq_len, pred_len, channels
        self.wavelet, self.level = pywt.Wavelet(wavelet), level
        coeffs = ptwt.wavedec(torch.zeros(1, channels, seq_len), self.wavelet, level=level)
        self.coeff_lengths = [c.shape[-1] for c in coeffs]
        self.projections = nn.ModuleList([ChannelLinear(channels, n, n) for n in self.coeff_lengths])
        self.final_proj = ChannelLinear(channels, seq_len, pred_len)

    def _wavedec(self, x):  # x [B, C, L] -> list of [B, C, n_i]
        b, c, l = x.shape
        rows = x.reshape(b * c, l)
        chunks = [ptwt.wavedec(rows[i:i + self.max_rows], self.wavelet, level=self.level)
                  for i in range(0, rows.shape[0], self.max_rows)]
        return [torch.cat([ch[k] for ch in chunks], dim=0).reshape(b, c, -1) for k in range(len(chunks[0]))]

    def _waverec(self, coeffs):  # list of [B, C, n_i] -> [B, C, L']
        b, c = coeffs[0].shape[:2]
        flat = [co.reshape(b * c, -1) for co in coeffs]
        parts = [ptwt.waverec([f[i:i + self.max_rows] for f in flat], self.wavelet)
                 for i in range(0, b * c, self.max_rows)]
        return torch.cat(parts, dim=0).reshape(b, c, -1)

    def forward(self, x):
        coeffs = self._wavedec(x.permute(0, 2, 1))
        projected = [proj(co) for proj, co in zip(self.projections, coeffs)]
        x_rec = self._waverec(projected)[:, :, :self.seq_len]
        return self.final_proj(x_rec).permute(0, 2, 1)


class WaveletEnhancedDLinear(nn.Module):
    def __init__(self, seq_len: int, pred_len: int, channels: int):
        super().__init__()
        self.time_backbone = DLinearIndividual(seq_len, pred_len, channels)
        self.wavelet_backbone = WaveletProjectionBranch(seq_len, pred_len, channels, wavelet="haar", level=1)
        self.alpha_raw = nn.Parameter(torch.tensor(0.0))

    def forward(self, x):
        alpha = torch.sigmoid(self.alpha_raw)
        return (1.0 - alpha) * self.time_backbone(x) + alpha * self.wavelet_backbone(x)


class FreqMLP(nn.Module):
    def __init__(self, seq_len: int, pred_len: int, channels: int, hidden_dim: int = 128):
        super().__init__()
        self.fc1 = nn.Linear(seq_len, hidden_dim)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(hidden_dim, pred_len)

    def forward(self, x):
        return self.fc2(self.relu(self.fc1(x.permute(0, 2, 1)))).permute(0, 2, 1)


class RevINWrapped(nn.Module):
    """Parameter-free RevIN around a Sept baseline (the same RevIN v2's linear models use)."""

    trainable = True

    def __init__(self, net: nn.Module):
        super().__init__()
        self.revin = RevINFree()
        self.net = net

    def forward(self, x, cycle_index=None):
        return self.revin(self.net(self.revin(x, "norm")), "denorm")


# ==========================================================================
# Builder
# ==========================================================================


def build_extra_model(name: str, seq_len: int, pred_len: int, channels: int, cycle_len: int) -> Tuple[nn.Module, Dict]:
    info: Dict[str, object] = {"source": SOURCES[name]}
    if name == "fourier_attn":
        m = TwoStageFourierAttentionNet(seq_len, pred_len, channels, d_model=64, n_heads=4, num_layers=2, dropout=0.1)
    elif name == "fourier_patch_attn":
        m = TwoStageFourierPatchAttentionNet(seq_len, pred_len, channels, patch_len=16, stride=8, d_model=64,
                                             n_heads=4, num_layers=2, dropout=0.2)
    elif name == "ftq_net":
        m = TwoStageFourierCrossAttentionNet(seq_len, pred_len, channels, n_heads=4, d_mlp=128, dropout=0.1)
    elif name == "tqnet":
        m = GenuineTQNet(seq_len, pred_len, channels, period_w=cycle_len, d_model=64, n_heads=4, d_mlp=128, dropout=0.1)
        info["period_w"] = cycle_len
    elif name == "freq_dlinear":
        m = RevINWrapped(FreqEnhancedDLinear(seq_len, pred_len, channels))
        info["revin"] = "parameter-free wrapper (v2 protocol; Sept source had none)"
    elif name == "wavelet_dlinear":
        m = RevINWrapped(WaveletEnhancedDLinear(seq_len, pred_len, channels))
        info["revin"] = "parameter-free wrapper (v2 protocol; Sept source had none)"
    elif name == "freq_mlp":
        m = RevINWrapped(FreqMLP(seq_len, pred_len, channels, hidden_dim=128))
        info["revin"] = "parameter-free wrapper (v2 protocol; Sept source had none)"
        info["model_notes"] = "FreqMLP contains no frequency transform (time-domain shared MLP)"
    else:
        raise ValueError(f"Unknown extra model '{name}'. Known: {EXTRA_TRAINED}")
    m.trainable = True
    return m, info
