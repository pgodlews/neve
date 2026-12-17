"""Leeds / UK 0.25-deg Regional Weather Forecaster (ConvNeXt-ResUNet + FlashAttention Bottleneck).

Predicts:
  1. Residual 3-hour state evolution across all 18 ERA5 surface variables (with physical limits).
  2. Calibrated wet/dry rain-occurrence logit P(tp > 0) at t + 3h.
"""
from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from config import GRID_HW, NONNEG_IDXS, UNIT_IDXS


class ResBlock(nn.Module):
    def __init__(self, c_in: int, c_out: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.GroupNorm(16, c_in),
            nn.GELU(),
            nn.Conv2d(c_in, c_out, 3, padding=1),
            nn.GroupNorm(16, c_out),
            nn.GELU(),
            nn.Conv2d(c_out, c_out, 3, padding=1),
        )
        self.skip = nn.Conv2d(c_in, c_out, 1) if c_in != c_out else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x) + self.skip(x)


class AttnConvNeXtBlock(nn.Module):
    """Full-domain FlashAttention (SDPA) + 7x7 depthwise ConvNeXt refinement at 12 x 34 (408 tokens)."""

    def __init__(self, dim: int, num_heads: int = 8):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.norm1 = nn.LayerNorm(dim)
        self.qkv = nn.Linear(dim, dim * 3)
        self.proj = nn.Linear(dim, dim)

        self.norm2 = nn.GroupNorm(16, dim)
        self.dw = nn.Conv2d(dim, dim, kernel_size=7, padding=3, groups=dim)
        self.mlp = nn.Sequential(nn.Conv2d(dim, dim * 2, 1), nn.GELU(), nn.Conv2d(dim * 2, dim, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x.shape
        tokens = x.flatten(2).transpose(1, 2)  # (B, H*W, C)
        h = self.norm1(tokens)
        qkv = self.qkv(h).reshape(B, H * W, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        attn = F.scaled_dot_product_attention(q, k, v)
        attn = attn.transpose(1, 2).reshape(B, H * W, C)
        x = x + self.proj(attn).transpose(1, 2).reshape(B, C, H, W)
        x = x + self.mlp(self.dw(self.norm2(x)))
        return x


class LeedsUKWeatherNet(nn.Module):
    """Native 0.25-deg regional forecaster over (90, 270) North Atlantic + UK + W. Europe."""

    def __init__(
        self,
        n_vars: int = 18,
        base: int = 64,
        n_attn: int = 4,
        static_geo: torch.Tensor | None = None,
        lower_norm: torch.Tensor | None = None,
        upper_norm: torch.Tensor | None = None,
    ):
        super().__init__()
        # Inputs: [x_{t-3h}, x_t, x_t - x_{t-3h}] (3*n_vars) + static (4) + time (4)
        in_ch = n_vars * 3 + 8
        self.stem = nn.Conv2d(in_ch, base, 3, padding=1)
        self.e1 = ResBlock(base, base)                          # 96 x 272
        self.d1 = nn.Conv2d(base, base * 2, 3, stride=2, padding=1)       # 48 x 136
        self.e2 = ResBlock(base * 2, base * 2)
        self.d2 = nn.Conv2d(base * 2, base * 4, 3, stride=2, padding=1)   # 24 x 68
        self.e3 = ResBlock(base * 4, base * 4)
        self.d3 = nn.Conv2d(base * 4, 384, 3, stride=2, padding=1)        # 12 x 34 (408 tokens)
        self.mid = nn.Sequential(*[AttnConvNeXtBlock(384, num_heads=8) for _ in range(n_attn)])
        self.u3 = nn.ConvTranspose2d(384, base * 4, 2, stride=2)
        self.c3 = ResBlock(base * 8, base * 4)
        self.u2 = nn.ConvTranspose2d(base * 4, base * 2, 2, stride=2)
        self.c2 = ResBlock(base * 4, base * 2)
        self.u1 = nn.ConvTranspose2d(base * 2, base, 2, stride=2)
        self.c1 = ResBlock(base * 2, base)

        self.state_head = nn.Sequential(nn.GroupNorm(16, base), nn.GELU(), nn.Conv2d(base, n_vars, 3, padding=1))
        self.rain_head = nn.Sequential(nn.GroupNorm(16, base), nn.GELU(), nn.Conv2d(base, 1, 3, padding=1))
        nn.init.zeros_(self.state_head[-1].weight)
        nn.init.zeros_(self.state_head[-1].bias)

        H, W = GRID_HW
        self.register_buffer("static_geo", static_geo if static_geo is not None else torch.zeros(4, H, W), persistent=False)
        self.register_buffer("lower_norm", lower_norm if lower_norm is not None else torch.full((1, n_vars, 1, 1), -1e6), persistent=False)
        self.register_buffer("upper_norm", upper_norm if upper_norm is not None else torch.full((1, n_vars, 1, 1), 1e6), persistent=False)

    @staticmethod
    def _time_channels(hours: torch.Tensor, H: int, W: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        h = hours.to(device=device, dtype=torch.float32)
        tod = 2.0 * math.pi * (h % 24.0) / 24.0
        doy = 2.0 * math.pi * ((h / 24.0) % 365.2425) / 365.2425
        feats = torch.stack([torch.sin(tod), torch.cos(tod), torch.sin(doy), torch.cos(doy)], dim=1)
        return feats[:, :, None, None].expand(-1, -1, H, W).to(dtype)

    def forward(self, x_prev: torch.Tensor, x_now: torch.Tensor, hours: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        B, _, H, W = x_now.shape
        geo = self.static_geo.to(device=x_now.device, dtype=x_now.dtype).unsqueeze(0).expand(B, -1, -1, -1)
        tfeat = self._time_channels(hours, H, W, x_now.device, x_now.dtype)
        inp = torch.cat([x_prev, x_now, x_now - x_prev, geo, tfeat], dim=1)
        # Pad (90, 270) -> (96, 272) cleanly (divisible by 16)
        pad_h = (16 - H % 16) % 16
        pad_w = (16 - W % 16) % 16
        if pad_h or pad_w:
            inp = F.pad(inp, (0, pad_w, 0, pad_h), mode="replicate")
        e1 = self.e1(self.stem(inp))
        e2 = self.e2(self.d1(e1))
        e3 = self.e3(self.d2(e2))
        m = self.mid(self.d3(e3))
        x = self.c3(torch.cat([self.u3(m), e3], dim=1))
        x = self.c2(torch.cat([self.u2(x), e2], dim=1))
        x = self.c1(torch.cat([self.u1(x), e1], dim=1))
        if pad_h or pad_w:
            x = x[:, :, :H, :W]
        state = x_now + self.state_head(x)
        state = torch.clamp(state, min=self.lower_norm.to(state.dtype), max=self.upper_norm.to(state.dtype))
        rain_logit = self.rain_head(x).squeeze(1)   # (B, H, W)
        return state, rain_logit


def build_static_and_bounds(stats: dict, static_npz: dict) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    lats = np.asarray(static_npz["lats"], dtype=np.float32)
    lons = np.asarray(static_npz["lons"], dtype=np.float32)
    lons_w = np.where(lons > 180.0, lons - 360.0, lons)
    lat_g, lon_g = np.meshgrid(lats, lons_w, indexing="ij")
    static_geo = torch.tensor(
        np.stack([
            (lat_g - 56.0) / 12.0,
            (lon_g + 11.0) / 35.0,
            np.asarray(static_npz["land_mask"], dtype=np.float32),
            np.asarray(static_npz["orography_norm"], dtype=np.float32),
        ], axis=0),
        dtype=torch.float32,
    )
    mean = np.asarray(stats["mean"], dtype=np.float32)
    std = np.asarray(stats["std"], dtype=np.float32)
    n_vars = len(mean)
    lo = np.full(n_vars, -1e6, dtype=np.float32)
    hi = np.full(n_vars, 1e6, dtype=np.float32)
    for idx in NONNEG_IDXS + UNIT_IDXS:
        lo[idx] = -mean[idx] / std[idx]
    for idx in UNIT_IDXS:
        hi[idx] = (1.0 - mean[idx]) / std[idx]
    return (
        static_geo,
        torch.tensor(lo, dtype=torch.float32).view(1, n_vars, 1, 1),
        torch.tensor(hi, dtype=torch.float32).view(1, n_vars, 1, 1),
    )
