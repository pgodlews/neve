"""Train & evaluate the 47-year Leeds / UK 0.25-deg Regional Weather Forecaster on one RTX 3090.

Supports:
  - Stage 1: single-step 3h forecasting (18 surface vars + exact wet/dry rain probability)
  - Stage 2: multi-step autoregressive rollout fine-tuning (6h -> 12h -> 24h) with gradient checkpointing
  - Fair cross-profile evaluation: train on compact / standard / fine and always evaluate on fine 2025-2026!
"""
import argparse
import bisect
import json
import math
import os
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import save_file
from torch.utils.checkpoint import checkpoint

from config import (
    DATA_ROOT,
    GRID_HW,
    GUST_IDX,
    LEEDS_COL,
    LEEDS_LAT,
    LEEDS_LON,
    LEEDS_ROW,
    MSL_IDX,
    RUNS_ROOT,
    SSRD_IDX,
    STEP_HOURS,
    TCC_IDX,
    TP_IDX,
    VARS_LONG,
)
from model import LeedsUKWeatherNet, build_static_and_bounds

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
torch.backends.cudnn.benchmark = True


def save_json(path: Path, obj: dict) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2) + "\n")
    os.replace(tmp, path)


class MultiYearMmapArchive:
    """Zero-copy memory-mapped index over consecutive yearly .npy shards."""

    def __init__(self, data_dir: Path, years: list[int]):
        self.arrays = []
        self.wets = []
        self.hours = []
        self.cum = [0]
        for y in years:
            p = data_dir / f"{y}.npy"
            if not p.exists():
                raise FileNotFoundError(f"Missing materialized year shard: {p}")
            a = np.load(p, mmap_mode="r")
            w = np.load(data_dir / f"{y}_wet.npy", mmap_mode="r")
            h = np.load(data_dir / f"{y}_hours.npy")
            self.arrays.append(a)
            self.wets.append(w)
            self.hours.append(h)
            self.cum.append(self.cum[-1] + len(a))
        self.total = self.cum[-1]

    def get_frame(self, g: int) -> tuple[np.ndarray, np.ndarray, int]:
        yi = bisect.bisect_right(self.cum, g) - 1
        li = g - self.cum[yi]
        return self.arrays[yi][li], self.wets[yi][li], int(self.hours[yi][li])


class RolloutDataset(torch.utils.data.Dataset):
    def __init__(self, archive: MultiYearMmapArchive, rollout_steps: int = 1, anchor_stride: int = 1):
        self.archive = archive
        self.rollout_steps = rollout_steps
        self.anchors = np.arange(1, archive.total - rollout_steps, anchor_stride, dtype=np.int64)

    def __len__(self) -> int:
        return len(self.anchors)

    def __getitem__(self, idx: int):
        a = int(self.anchors[idx])
        seq = np.empty((self.rollout_steps + 2, len(VARS_LONG), *GRID_HW), dtype=np.float32)
        wets = np.empty((self.rollout_steps, *GRID_HW), dtype=np.float32)
        x0, _, _ = self.archive.get_frame(a - 1)
        x1, _, h1 = self.archive.get_frame(a)
        seq[0] = x0
        seq[1] = x1
        for k in range(self.rollout_steps):
            xk, wk, _ = self.archive.get_frame(a + 1 + k)
            seq[2 + k] = xk
            wets[k] = wk
        return torch.from_numpy(seq), torch.from_numpy(wets), torch.tensor(h1, dtype=torch.int64)


def make_spatial_weights(device: torch.device) -> torch.Tensor:
    """Cosine-tapered interior weight (0.25 at outer 12-cell rim, 1.0 inside) + 2x focus around Leeds/UK."""
    H, W = GRID_HW
    rim = 12
    wy = np.ones(H, dtype=np.float32)
    wx = np.ones(W, dtype=np.float32)
    ramp = 0.25 + 0.75 * 0.5 * (1.0 - np.cos(np.pi * np.linspace(0.0, 1.0, rim)))
    wy[:rim] = ramp
    wy[-rim:] = ramp[::-1]
    wx[:rim] = ramp
    wx[-rim:] = ramp[::-1]
    base_w = wy[:, None] * wx[None, :]
    yy, xx = np.meshgrid(np.arange(H), np.arange(W), indexing="ij")
    uk_boost = 1.0 + 1.0 * np.exp(-0.5 * (((yy - LEEDS_ROW) / 12.0) ** 2 + ((xx - LEEDS_COL) / 12.0) ** 2))
    w = (base_w * uk_boost).astype(np.float32)
    w /= w.mean()
    return torch.tensor(w, dtype=torch.float32, device=device).view(1, 1, H, W)


def roc_auc_numpy(y_true: np.ndarray, scores: np.ndarray) -> float:
    order = np.argsort(scores)
    y = y_true[order]
    n_pos = float(y.sum())
    n_neg = float(len(y) - n_pos)
    if n_pos == 0 or n_neg == 0:
        return 0.5
    ranks = np.arange(1, len(y) + 1, dtype=np.float64)
    return float((ranks[y == 1].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--profile", choices=["fine", "standard", "compact"], default="fine")
    ap.add_argument("--run-name", type=str, default=None)
    ap.add_argument("--train-start", type=int, default=1979)
    ap.add_argument("--train-end", type=int, default=2024)
    ap.add_argument("--val-years", type=int, nargs="+", default=[2025, 2026])
    ap.add_argument("--eval-profile", type=str, default="fine", help="Always evaluate against fine ground truth")
    ap.add_argument("--stage1-epochs", type=int, default=12)
    ap.add_argument("--stage2-schedule", type=str, default="2:2,4:2,8:2", help="steps:epochs pairs, e.g. 2:2,4:2,8:2")
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--rollout-batch", type=int, default=24)
    ap.add_argument("--lr1", type=float, default=1e-3)
    ap.add_argument("--lr2", type=float, default=2e-4)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--resume-stage1", action="store_true")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16

    data_dir = DATA_ROOT / args.profile
    eval_dir = DATA_ROOT / args.eval_profile
    run_name = args.run_name or f"leeds_uk_{args.profile}_{args.train_start}_{args.train_end}"
    out_dir = RUNS_ROOT / run_name
    out_dir.mkdir(parents=True, exist_ok=True)

    stats = json.loads((data_dir / "stats.json").read_text())
    static_npz = dict(np.load(data_dir / "static_fields.npz"))
    eval_stats = json.loads((eval_dir / "stats.json").read_text())
    save_json(out_dir / "stats.json", stats)
    np.savez(out_dir / "static_fields.npz", **static_npz)

    train_years = list(range(args.train_start, args.train_end + 1))
    tr_arc = MultiYearMmapArchive(data_dir, train_years)
    va_arc = MultiYearMmapArchive(eval_dir, args.val_years)
    print(
        f"[{run_name}] profile={args.profile} | eval={args.eval_profile} | "
        f"train={tr_arc.total:,} frames ({args.train_start}-{args.train_end}) | "
        f"val={va_arc.total:,} frames ({args.val_years}) | amp={amp_dtype}",
        flush=True,
    )

    static_geo, lo_norm, hi_norm = build_static_and_bounds(stats, static_npz)
    model = LeedsUKWeatherNet(len(VARS_LONG), base=64, n_attn=4, static_geo=static_geo, lower_norm=lo_norm, upper_norm=hi_norm).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"LeedsUKWeatherNet parameters: {n_params:,}", flush=True)

    sp_w = make_spatial_weights(device)

    def step_loss(pred_s, pred_rain, true_s, true_wet):
        mse = (sp_w * (pred_s - true_s) ** 2).mean()
        bce = (sp_w.squeeze(1) * F.binary_cross_entropy_with_logits(pred_rain, true_wet, reduction="none")).mean()
        return mse + 0.15 * bce, mse, bce

    # If evaluating against a different profile whose stats differ slightly, rescale val tensors cleanly
    tr_mean = torch.tensor(stats["mean"], dtype=torch.float32, device=device).view(1, -1, 1, 1)
    tr_std = torch.tensor(stats["std"], dtype=torch.float32, device=device).view(1, -1, 1, 1)
    ev_mean = torch.tensor(eval_stats["mean"], dtype=torch.float32, device=device).view(1, -1, 1, 1)
    ev_std = torch.tensor(eval_stats["std"], dtype=torch.float32, device=device).view(1, -1, 1, 1)
    same_stats = torch.allclose(tr_mean, ev_mean) and torch.allclose(tr_std, ev_std)

    def align_eval_to_train(x_ev: torch.Tensor) -> torch.Tensor:
        if same_stats:
            return x_ev
        # Convert eval-normalized -> physical -> train-normalized
        return (x_ev * ev_std + ev_mean - tr_mean) / tr_std

    # ------------------------------------------------------------------ Stage 1
    step1_path = out_dir / "best_step1.pt"
    s1_hist = []
    if args.resume_stage1 and step1_path.exists():
        ck1 = torch.load(step1_path, map_location=device, weights_only=False)
        best_s1 = float(ck1["val_mse"])
        print(f"[Stage 1] Reusing {step1_path} (val_mse={best_s1:.5f})", flush=True)
    else:
        tr_dl = torch.utils.data.DataLoader(
            RolloutDataset(tr_arc, 1), batch_size=args.batch_size, shuffle=True,
            num_workers=4, pin_memory=True, persistent_workers=True, drop_last=True,
        )
        va_dl = torch.utils.data.DataLoader(
            RolloutDataset(va_arc, 1), batch_size=args.batch_size, shuffle=False,
            num_workers=4, pin_memory=True, persistent_workers=True,
        )
        opt1 = torch.optim.AdamW(model.parameters(), lr=args.lr1, weight_decay=1e-4)
        sched1 = torch.optim.lr_scheduler.CosineAnnealingLR(opt1, T_max=args.stage1_epochs, eta_min=args.lr1 * 0.05)
        best_s1 = float("inf")
        t_s1 = time.time()

        for ep in range(args.stage1_epochs):
            t_ep = time.time()
            model.train()
            tr_tot = tr_mse = tr_n = 0.0
            for seq, wets, hrs in tr_dl:
                seq = seq.to(device, non_blocking=True)
                wets = wets.to(device, non_blocking=True)
                opt1.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=device.type == "cuda"):
                    p_s, p_r = model(seq[:, 0], seq[:, 1], hrs)
                    loss, mse, _ = step_loss(p_s, p_r, seq[:, 2], wets[:, 0])
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt1.step()
                bs = seq.size(0)
                tr_tot += loss.item() * bs
                tr_mse += mse.item() * bs
                tr_n += bs
            sched1.step()

            model.eval()
            va_mse = va_bce = va_pers = va_n = 0.0
            with torch.no_grad():
                for seq, wets, hrs in va_dl:
                    seq = seq.to(device, non_blocking=True)
                    wets = wets.to(device, non_blocking=True)
                    x0 = align_eval_to_train(seq[:, 0])
                    x1 = align_eval_to_train(seq[:, 1])
                    y2 = align_eval_to_train(seq[:, 2])
                    with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=device.type == "cuda"):
                        p_s, p_r = model(x0, x1, hrs)
                        _, mse, bce = step_loss(p_s, p_r, y2, wets[:, 0])
                        pmse = (sp_w * (x1 - y2) ** 2).mean()
                    bs = seq.size(0)
                    va_mse += mse.item() * bs
                    va_bce += bce.item() * bs
                    va_pers += pmse.item() * bs
                    va_n += bs

            rec = {
                "stage": 1, "epoch": ep + 1,
                "train_mse": round(tr_mse / tr_n, 5),
                "val_mse": round(va_mse / va_n, 5),
                "val_rain_bce": round(va_bce / va_n, 5),
                "pers_mse": round(va_pers / va_n, 5),
                "lr": round(opt1.param_groups[0]["lr"], 6),
                "seconds": round(time.time() - t_ep, 1),
            }
            s1_hist.append(rec)
            mark = ""
            if rec["val_mse"] < best_s1:
                best_s1 = rec["val_mse"]
                torch.save({"model_state": model.state_dict(), "val_mse": best_s1, "epoch": ep + 1}, step1_path)
                mark = " *best*"
            save_json(out_dir / "metrics.json", {"stage1": s1_hist, "best_step1_mse": best_s1})
            print(
                f"[Stage 1] Ep {ep+1:2d}/{args.stage1_epochs} | train MSE {rec['train_mse']:.5f} | "
                f"val MSE {rec['val_mse']:.5f} (pers {rec['pers_mse']:.5f}) | rain BCE {rec['val_rain_bce']:.4f} | "
                f"{rec['seconds']:.1f}s{mark}",
                flush=True,
            )
        print(f"Stage 1 finished in {(time.time() - t_s1)/60:.1f} min | best 3h val MSE = {best_s1:.5f}", flush=True)

    # ------------------------------------------------------------------ Stage 2
    model.load_state_dict(torch.load(step1_path, map_location=device, weights_only=False)["model_state"])
    schedule = [(int(s), int(e)) for part in args.stage2_schedule.split(",") for s, e in [part.split(":")]]
    total_s2_ep = sum(e for _, e in schedule)
    opt2 = torch.optim.AdamW(model.parameters(), lr=args.lr2, weight_decay=1e-4)
    sched2 = torch.optim.lr_scheduler.CosineAnnealingLR(opt2, T_max=total_s2_ep, eta_min=args.lr2 * 0.1)

    va8_dl = torch.utils.data.DataLoader(
        RolloutDataset(va_arc, 8, anchor_stride=4), batch_size=args.rollout_batch, shuffle=False,
        num_workers=4, pin_memory=True,
    )
    s2_hist = []
    best_24h = float("inf")
    roll_path = out_dir / "best_rollout.pt"
    t_s2 = time.time()
    ep_g = 0

    for n_steps, n_ep in schedule:
        # Stride 2 (6-hourly anchors) keeps multi-step Stage 2 fast while covering all 46 years
        stride = 2 if n_steps <= 4 else 4
        tr_r_dl = torch.utils.data.DataLoader(
            RolloutDataset(tr_arc, n_steps, anchor_stride=stride),
            batch_size=args.rollout_batch, shuffle=True, num_workers=4, pin_memory=True, drop_last=True,
        )
        for _ in range(n_ep):
            ep_g += 1
            t_ep = time.time()
            model.train()
            tr_l = tr_n = 0.0
            for seq, wets, hrs in tr_r_dl:
                seq = seq.to(device, non_blocking=True)
                wets = wets.to(device, non_blocking=True)
                prev_s, cur_s = seq[:, 0], seq[:, 1]
                t_cur = hrs.clone()
                opt2.zero_grad(set_to_none=True)
                loss = 0.0
                with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=device.type == "cuda"):
                    for k in range(n_steps):
                        nxt_s, r_logit = checkpoint(model, prev_s, cur_s, t_cur, use_reentrant=False)
                        sl, _, _ = step_loss(nxt_s, r_logit, seq[:, 2 + k], wets[:, k])
                        loss = loss + sl / n_steps
                        prev_s, cur_s = cur_s, nxt_s
                        t_cur = t_cur + STEP_HOURS
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt2.step()
                tr_l += loss.item() * seq.size(0)
                tr_n += seq.size(0)
            sched2.step()

            model.eval()
            va24 = va_n = 0.0
            with torch.no_grad():
                for seq, _, hrs in va8_dl:
                    seq = seq.to(device, non_blocking=True)
                    prev_s = align_eval_to_train(seq[:, 0])
                    cur_s = align_eval_to_train(seq[:, 1])
                    tgt24 = align_eval_to_train(seq[:, 9])   # 8 x 3h = +24h
                    t_cur = hrs.clone()
                    with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=device.type == "cuda"):
                        for k in range(8):
                            nxt_s, _ = model(prev_s, cur_s, t_cur)
                            prev_s, cur_s = cur_s, nxt_s
                            t_cur = t_cur + STEP_HOURS
                        va24 += (sp_w * (cur_s - tgt24) ** 2).mean().item() * seq.size(0)
                    va_n += seq.size(0)

            rec = {
                "stage": 2, "epoch": ep_g, "rollout_steps": n_steps,
                "train_roll_loss": round(tr_l / tr_n, 5),
                "val_24h_mse": round(va24 / va_n, 5),
                "seconds": round(time.time() - t_ep, 1),
            }
            s2_hist.append(rec)
            mark = ""
            if rec["val_24h_mse"] < best_24h:
                best_24h = rec["val_24h_mse"]
                torch.save({"model_state": model.state_dict(), "val_24h_mse": best_24h, "epoch": ep_g}, roll_path)
                mark = " *best*"
            save_json(out_dir / "metrics.json", {"stage1": s1_hist, "stage2": s2_hist, "best_step1_mse": best_s1, "best_val_24h_mse": best_24h})
            print(
                f"[Stage 2 | {n_steps*STEP_HOURS:2d}h rollout] Ep {ep_g:2d}/{total_s2_ep} | "
                f"train {rec['train_roll_loss']:.5f} | val 24h MSE {rec['val_24h_mse']:.5f} | "
                f"{rec['seconds']:.1f}s{mark}",
                flush=True,
            )
    print(f"Stage 2 finished in {(time.time() - t_s2)/60:.1f} min | best 24h val MSE = {best_24h:.5f}", flush=True)

    # Save clean safetensors + config.json
    best_state = {k: v.contiguous().cpu() for k, v in torch.load(roll_path, map_location="cpu", weights_only=False)["model_state"].items()}
    save_file(best_state, str(out_dir / "model.safetensors"), metadata={"profile": args.profile, "eval_profile": args.eval_profile})
    model_cfg = {
        "architecture": "LeedsUKWeatherNet",
        "parameters": n_params,
        "grid_hw": list(GRID_HW),
        "lat_box": [45.25, 67.50],
        "lon_box": [315.0, 22.25],
        "tiles": [32, 46, 47, 48, 62, 63],
        "leeds_row_col": [LEEDS_ROW, LEEDS_COL],
        "leeds_lat_lon": [LEEDS_LAT, LEEDS_LON],
        "step_hours": STEP_HOURS,
        "base_channels": 64,
        "n_attn_blocks": 4,
        "channels": VARS_LONG,
        "train_profile": args.profile,
        "eval_profile": args.eval_profile,
        "train_years": [args.train_start, args.train_end],
        "val_years": args.val_years,
    }
    save_json(out_dir / "config.json", model_cfg)

    # ------------------------------------------------------------------ Full Evaluation (+3h .. +48h)
    model.load_state_dict(best_state, strict=True)
    model.eval()
    MAX_STEPS = 16   # 16 x 3h = +48 hours
    C = len(VARS_LONG)

    def to_phys(arr_tr_norm: torch.Tensor) -> torch.Tensor:
        phys = arr_tr_norm * tr_std + tr_mean
        out = phys.clone()
        out[:, MSL_IDX] = phys[:, MSL_IDX] * 0.01                                # Pa -> hPa
        out[:, TP_IDX] = torch.expm1(torch.clamp(phys[:, TP_IDX], min=0.0))      # log1p(mm/h) -> mm/h
        out[:, SSRD_IDX] = torch.clamp(phys[:, SSRD_IDX], min=0.0) / 3600.0      # J/m2/h -> W/m2
        return out

    # Evaluate every 12 hours across 2025-2026-08 (~1,200 rollouts across all seasons)
    eval_anchors = np.arange(1, va_arc.total - MAX_STEPS, 4, dtype=np.int64)
    # Interior box (trim 12 cells = 3 deg border)
    sl_y, sl_x = slice(12, GRID_HW[0] - 12), slice(12, GRID_HW[1] - 12)

    sq_int_m = torch.zeros(MAX_STEPS, C, device=device)
    sq_int_p = torch.zeros(MAX_STEPS, C, device=device)
    sq_lds_m = torch.zeros(MAX_STEPS, C, device=device)
    sq_lds_p = torch.zeros(MAX_STEPS, C, device=device)
    lds_rain_probs = [[] for _ in range(MAX_STEPS)]
    lds_rain_trues = [[] for _ in range(MAX_STEPS)]
    lds_rain_pers = []
    n_eval = 0

    # Capture a dramatic winter 2025 48h meteogram for Leeds (e.g. Storm Éowyn, 2025-01-23 12 UTC!)
    val_hours_all = np.concatenate(va_arc.hours)
    eowyn_h = int(np.datetime64("2025-01-23T12", "h").astype(np.int64))
    meteo_anc = int(np.argmin(np.abs(val_hours_all - eowyn_h)))
    meteo_anc = max(1, min(meteo_anc, va_arc.total - MAX_STEPS - 1))
    meteo_pred_phys, meteo_true_phys, meteo_probs = [], [], []

    with torch.no_grad():
        for b0 in range(0, len(eval_anchors), 16):
            anc = eval_anchors[b0:b0 + 16]
            B = len(anc)
            prev_np = np.stack([va_arc.get_frame(int(a) - 1)[0] for a in anc]).astype(np.float32)
            cur_np = np.stack([va_arc.get_frame(int(a))[0] for a in anc]).astype(np.float32)
            wet0_np = np.stack([va_arc.get_frame(int(a))[1][LEEDS_ROW, LEEDS_COL] for a in anc]).astype(np.float32)
            lds_rain_pers.append(wet0_np)
            hrs_t = torch.tensor([va_arc.get_frame(int(a))[2] for a in anc], dtype=torch.int64)

            prev_s = align_eval_to_train(torch.from_numpy(prev_np).to(device))
            cur_s = align_eval_to_train(torch.from_numpy(cur_np).to(device))
            init_p = to_phys(cur_s)
            t_cur = hrs_t.clone()

            for k in range(MAX_STEPS):
                with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=device.type == "cuda"):
                    nxt_s, r_logit = model(prev_s, cur_s, t_cur)
                tgt_np = np.stack([va_arc.get_frame(int(a) + 1 + k)[0] for a in anc]).astype(np.float32)
                wet_np = np.stack([va_arc.get_frame(int(a) + 1 + k)[1][LEEDS_ROW, LEEDS_COL] for a in anc]).astype(np.float32)
                tgt_s = align_eval_to_train(torch.from_numpy(tgt_np).to(device))

                pred_p = to_phys(nxt_s.float())
                true_p = to_phys(tgt_s)
                sq_int_m[k] += ((pred_p[:, :, sl_y, sl_x] - true_p[:, :, sl_y, sl_x]) ** 2).mean(dim=(2, 3)).sum(dim=0)
                sq_int_p[k] += ((init_p[:, :, sl_y, sl_x] - true_p[:, :, sl_y, sl_x]) ** 2).mean(dim=(2, 3)).sum(dim=0)
                sq_lds_m[k] += ((pred_p[:, :, LEEDS_ROW, LEEDS_COL] - true_p[:, :, LEEDS_ROW, LEEDS_COL]) ** 2).sum(dim=0)
                sq_lds_p[k] += ((init_p[:, :, LEEDS_ROW, LEEDS_COL] - true_p[:, :, LEEDS_ROW, LEEDS_COL]) ** 2).sum(dim=0)

                lds_rain_probs[k].append(torch.sigmoid(r_logit[:, LEEDS_ROW, LEEDS_COL].float()).cpu().numpy())
                lds_rain_trues[k].append(wet_np)
                prev_s, cur_s = cur_s, nxt_s
                t_cur = t_cur + STEP_HOURS
            n_eval += B

        # Single 48h Storm Éowyn rollout for Leeds meteogram & UK 24h map
        p0, _, _ = va_arc.get_frame(meteo_anc - 1)
        p1, _, h1 = va_arc.get_frame(meteo_anc)
        prev_s = align_eval_to_train(torch.from_numpy(p0.astype(np.float32))[None].to(device))
        cur_s = align_eval_to_train(torch.from_numpy(p1.astype(np.float32))[None].to(device))
        t_cur = torch.tensor([h1], dtype=torch.int64)
        for k in range(MAX_STEPS):
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=device.type == "cuda"):
                nxt_s, r_logit = model(prev_s, cur_s, t_cur)
            t_np, _, _ = va_arc.get_frame(meteo_anc + 1 + k)
            tgt_s = align_eval_to_train(torch.from_numpy(t_np.astype(np.float32))[None].to(device))
            meteo_pred_phys.append(to_phys(nxt_s.float())[0].cpu().numpy())
            meteo_true_phys.append(to_phys(tgt_s)[0].cpu().numpy())
            meteo_probs.append(float(torch.sigmoid(r_logit[0, LEEDS_ROW, LEEDS_COL].float()).item()))
            prev_s, cur_s = cur_s, nxt_s
            t_cur = t_cur + STEP_HOURS

    rmse_int_m = torch.sqrt(sq_int_m / n_eval).cpu().numpy()
    rmse_int_p = torch.sqrt(sq_int_p / n_eval).cpu().numpy()
    rmse_lds_m = torch.sqrt(sq_lds_m / n_eval).cpu().numpy()
    rmse_lds_p = torch.sqrt(sq_lds_p / n_eval).cpu().numpy()

    KEY_VARS = [
        (0, "2m_temperature", "K"),
        (9, "mean_sea_level_pressure", "hPa"),
        (4, "10m_u_component_of_wind", "m/s"),
        (5, "10m_v_component_of_wind", "m/s"),
        (8, "instantaneous_10m_wind_gust", "m/s"),
        (14, "total_column_water_vapour", "kg/m2"),
        (11, "total_cloud_cover", "0-1"),
        (12, "total_precipitation", "mm/h"),
        (15, "surface_solar_radiation_downwards", "W/m2"),
    ]
    print(f"\nEvaluated {n_eval} 48h rollouts across {args.val_years} (Leeds point 53.75N, -1.50E):", flush=True)
    print(f"{'Variable':34s} | {'3h':>7s} | {'12h':>7s} | {'24h':>7s} | {'48h':>7s} | {'24h Pers':>8s}", flush=True)
    print("-" * 86, flush=True)
    leeds_metrics = {}
    interior_metrics = {}
    for idx, name, u in KEY_VARS:
        print(f"{name:34s} | {rmse_lds_m[0,idx]:7.3f} | {rmse_lds_m[3,idx]:7.3f} | {rmse_lds_m[7,idx]:7.3f} | {rmse_lds_m[15,idx]:7.3f} | {rmse_lds_p[7,idx]:8.3f}", flush=True)
        leeds_metrics[name] = {
            "unit": u,
            "rmse_3h": round(float(rmse_lds_m[0, idx]), 4),
            "rmse_6h": round(float(rmse_lds_m[1, idx]), 4),
            "rmse_12h": round(float(rmse_lds_m[3, idx]), 4),
            "rmse_24h": round(float(rmse_lds_m[7, idx]), 4),
            "rmse_48h": round(float(rmse_lds_m[15, idx]), 4),
            "pers_24h": round(float(rmse_lds_p[7, idx]), 4),
        }
        interior_metrics[name] = {
            "unit": u,
            "rmse_3h": round(float(rmse_int_m[0, idx]), 4),
            "rmse_12h": round(float(rmse_int_m[3, idx]), 4),
            "rmse_24h": round(float(rmse_int_m[7, idx]), 4),
            "rmse_48h": round(float(rmse_int_m[15, idx]), 4),
            "pers_24h": round(float(rmse_int_p[7, idx]), 4),
        }

    rain_eval = {}
    pers_wet = np.concatenate(lds_rain_pers)
    for k, lbl in [(0, "3h"), (1, "6h"), (3, "12h"), (7, "24h"), (15, "48h")]:
        pr = np.concatenate(lds_rain_probs[k])
        yt = np.concatenate(lds_rain_trues[k])
        auc = roc_auc_numpy(yt, pr)
        acc = float(np.mean((pr >= 0.5) == (yt >= 0.5)))
        p_acc = float(np.mean(pers_wet == yt))
        rain_eval[lbl] = {"roc_auc": round(auc, 4), "accuracy": round(acc, 4), "pers_accuracy": round(p_acc, 4)}
    print("\nLeeds rain occurrence (exact tp > 0):", json.dumps(rain_eval, indent=2), flush=True)

    # Plots: 1) UK/Leeds rollout RMSE curves
    leads_h = np.arange(1, MAX_STEPS + 1) * STEP_HOURS
    fig, axes = plt.subplots(1, 4, figsize=(16, 4))
    for ax, (idx, ttl) in zip(axes, [(0, "Leeds 2m Temp (K)"), (9, "Leeds MSL Pressure (hPa)"), (8, "Leeds 10m Gust (m/s)"), (12, "Leeds Rain (mm/h)")]):
        ax.plot(leads_h, rmse_lds_m[:, idx], "o-", lw=2, label=f"LeedsUKNet ({args.profile})")
        ax.plot(leads_h, rmse_lds_p[:, idx], "s--", lw=1.4, label="Persistence")
        ax.set_title(ttl)
        ax.set_xlabel("Lead time (hours)")
        ax.set_ylabel("RMSE")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(out_dir / "uk_rollout_rmse.png", dpi=150)
    plt.close(fig)

    # 2) Leeds 48h Storm Éowyn Meteogram
    mp = np.stack(meteo_pred_phys)   # (16, 18, 90, 270)
    mt = np.stack(meteo_true_phys)
    init_ts = np.datetime64(int(h1), "h")
    fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(12, 8.5), sharex=True)
    ax1.plot(leads_h, mt[:, 0, LEEDS_ROW, LEEDS_COL] - 273.15, "k-o", lw=2, label="ERA5 fine Truth")
    ax1.plot(leads_h, mp[:, 0, LEEDS_ROW, LEEDS_COL] - 273.15, "tab:red", marker="s", lw=1.8, label="48h Autoregressive Forecast")
    ax1.set_ylabel("2m Temp (°C)")
    ax1.set_title(f"Leeds (53.75°N, 1.50°W) — 48h Forecast (init {init_ts} UTC, Storm Éowyn)")
    ax1.grid(alpha=0.3)
    ax1.legend()

    ax2.plot(leads_h, mt[:, GUST_IDX, LEEDS_ROW, LEEDS_COL], "k-o", lw=2, label="ERA5 Gust (m/s)")
    ax2.plot(leads_h, mp[:, GUST_IDX, LEEDS_ROW, LEEDS_COL], "tab:purple", marker="s", lw=1.8, label="Forecast Gust (m/s)")
    ax2_r = ax2.twinx()
    ax2_r.plot(leads_h, mt[:, MSL_IDX, LEEDS_ROW, LEEDS_COL], "k:", lw=1.4, alpha=0.6, label="Truth MSL (hPa)")
    ax2_r.plot(leads_h, mp[:, MSL_IDX, LEEDS_ROW, LEEDS_COL], "tab:cyan", ls="--", lw=1.6, label="Forecast MSL (hPa)")
    ax2.set_ylabel("10m Wind Gust (m/s)")
    ax2_r.set_ylabel("MSL Pressure (hPa)")
    ax2.grid(alpha=0.3)
    ax2.legend(loc="upper left", fontsize=8)
    ax2_r.legend(loc="upper right", fontsize=8)

    ax3.bar(leads_h - 0.5, mt[:, TP_IDX, LEEDS_ROW, LEEDS_COL], width=1.0, color="k", alpha=0.45, label="ERA5 Rain (mm/h)")
    ax3.bar(leads_h + 0.5, mp[:, TP_IDX, LEEDS_ROW, LEEDS_COL], width=1.0, color="tab:blue", alpha=0.75, label="Forecast Rain (mm/h)")
    ax3_r = ax3.twinx()
    ax3_r.plot(leads_h, np.array(meteo_probs) * 100.0, "tab:green", marker="^", lw=1.8, label="Rain Prob (%)")
    ax3_r.set_ylim(0, 105)
    ax3.set_ylabel("Rain (mm/h)")
    ax3_r.set_ylabel("Rain Prob (%)")
    ax3.set_xlabel("Forecast Lead Time (hours)")
    ax3.grid(alpha=0.3)
    ax3.legend(loc="upper left", fontsize=8)
    ax3_r.legend(loc="upper right", fontsize=8)
    plt.tight_layout()
    plt.savefig(out_dir / "leeds_meteogram_48h.png", dpi=150)
    plt.close(fig)

    # 3) +24h UK & North Atlantic map (index 7 = 24h, Storm Éowyn hitting UK!)
    lats = static_npz["lats"]
    lons_w = np.where(static_npz["lons"] > 180.0, static_npz["lons"] - 360.0, static_npz["lons"])
    extent = [lons_w[0], lons_w[-1], lats[-1], lats[0]]
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.4))
    for ax, arr, ttl in [(axes[0], mt[7], f"ERA5 fine Truth (+24h: {init_ts + np.timedelta64(24, 'h')} UTC)"), (axes[1], mp[7], "24h Forecast (Gusts + MSL)")]:
        im = ax.imshow(arr[GUST_IDX], extent=extent, cmap="magma_r", vmin=0, vmax=35)
        cs = ax.contour(lons_w, lats, arr[MSL_IDX], levels=np.arange(940, 1044, 4), colors="cyan", linewidths=0.7, alpha=0.8)
        ax.clabel(cs, inline=True, fontsize=7, fmt="%.0f")
        ax.plot(LEEDS_LON, LEEDS_LAT, "w*", ms=10, mec="k")
        ax.set_title(ttl, fontsize=9.5)
        plt.colorbar(im, ax=ax, shrink=0.8, label="m/s")
    err = mp[7, GUST_IDX] - mt[7, GUST_IDX]
    im2 = axes[2].imshow(err, extent=extent, cmap="bwr", vmin=-6, vmax=6)
    axes[2].plot(LEEDS_LON, LEEDS_LAT, "k*", ms=10)
    axes[2].set_title(f"24h Gust Error (RMSE={np.sqrt(np.mean(err**2)):.2f} m/s)", fontsize=9.5)
    plt.colorbar(im2, ax=axes[2], shrink=0.8, label="m/s")
    plt.tight_layout()
    plt.savefig(out_dir / "uk_forecast_24h.png", dpi=150)
    plt.close(fig)

    summary = {
        "run_name": run_name,
        "train_profile": args.profile,
        "eval_profile": args.eval_profile,
        "train_years": [args.train_start, args.train_end],
        "val_years": args.val_years,
        "parameters": n_params,
        "best_step1_3h_mse": round(best_s1, 5),
        "best_stage2_24h_mse": round(best_24h, 5),
        "leeds_metrics": leeds_metrics,
        "interior_metrics": interior_metrics,
        "leeds_rain_occurrence": rain_eval,
    }
    save_json(out_dir / "summary.json", summary)
    print(f"\nDONE! Saved trained model & diagnostics to {out_dir}", flush=True)


if __name__ == "__main__":
    main()
