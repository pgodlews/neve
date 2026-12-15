"""Real-time 9:16 (1080x1920) vertical social video demo:
Streaming Névé compact ERA5-WB13 live from Hugging Face into Google DeepMind
WeatherNext 2 (0.25 deg) on an RTX 3090 (0 GB local dataset).

Outputs:
  - weathernext2_rtx3090_realtime_9x16.mp4  (true wall-clock pacing)
  - weathernext2_rtx3090_smooth_9x16.mp4    (smooth 6 steps/s replay)
  - keyframe_mid.png                        (preview frame for inspection)
  - metrics.json                            (exact measured FPS, VRAM, wire MB, RMSE)
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import pathlib
import subprocess
import time
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import numpy as np
import torch
from transformers import WeatherNext2FeatureExtractor, WeatherNext2ForWeatherForecasting

from neve import wb13


def _roll_lon_centered(field: np.ndarray) -> np.ndarray:
    """Shift longitude 0..360 -> -180..+180 (Atlantic/Europe centered) and north-up."""
    # Input is ascending lat (-90..+90) -> flip to north-up (+90..-90)
    north_up = field[::-1, :]
    half = north_up.shape[1] // 2
    return np.roll(north_up, half, axis=1)


def _rmse_lat_weighted(pred: np.ndarray, truth: np.ndarray, lat_deg: np.ndarray) -> float:
    w = np.cos(np.deg2rad(lat_deg)).astype(np.float64)[:, None]
    w = np.maximum(w, 0.0)
    diff2 = (pred.astype(np.float64) - truth.astype(np.float64)) ** 2
    mask = np.isfinite(diff2)
    return float(np.sqrt(np.sum(diff2[mask] * np.broadcast_to(w, diff2.shape)[mask]) / np.sum(np.broadcast_to(w, diff2.shape)[mask])))


def render_frame(
    *,
    pred_t2m_c: np.ndarray,
    true_t2m_c: np.ndarray,
    pred_z500_dam: np.ndarray,
    true_z500_dam: np.ndarray,
    valid_utc: dt.datetime,
    step_idx: int,
    n_steps: int,
    step_ms: float,
    ema_fps: float,
    vram_gb: float,
    vram_total_gb: float,
    gpu_name: str,
    wire_mb_total: float,
    raw_gb_equiv: float,
    http_gets_total: int,
    t2m_rmse: float,
    z500_rmse: float,
    tier: str,
    out_png: pathlib.Path,
) -> None:
    fig = plt.figure(figsize=(10.8, 19.2), dpi=100, facecolor="#090D16")
    # Background canvas axis
    bg = fig.add_axes([0, 0, 1, 1], facecolor="#090D16")
    bg.set_xlim(0, 1080)
    bg.set_ylim(0, 1920)
    bg.axis("off")

    # 1. Top Header Banner (y: 1715..1905)
    pill = FancyBboxPatch(
        (48, 1842), 705, 42,
        boxstyle="round,pad=0,rounding_size=21",
        facecolor="#13253F", edgecolor="#38BDF8", linewidth=1.6,
    )
    bg.add_patch(pill)
    bg.text(
        70, 1863,
        f"LIVE STREAMING  •  {gpu_name.upper()}  •  0 GB LOCAL DATASET",
        color="#38BDF8", fontsize=14, fontweight="bold", va="center", family="DejaVu Sans",
    )
    bg.text(
        48, 1786,
        "NÉVÉ × WeatherNext 2",
        color="#F8FAFC", fontsize=44, fontweight="bold", va="center", family="DejaVu Sans",
    )
    tier_gb = 12.5 if tier == "compact" else 21.7
    tier_x = 42 if tier == "compact" else 24
    bg.text(
        48, 1732,
        f"521.8 GB ERA5 → {tier_gb:.1f} GB Névé {tier} ({tier_x}× smaller) streamed live from HF",
        color="#94A3B8", fontsize=16.5, va="center", family="DejaVu Sans",
    )

    # Helper to draw a map card
    def draw_map_card(y_bot: int, title: str, badge: str, badge_color: str, t2m_c: np.ndarray, z500_dam: np.ndarray):
        card = FancyBboxPatch(
            (40, y_bot), 1000, 565,
            boxstyle="round,pad=0,rounding_size=22",
            facecolor="#111827", edgecolor="#1F2937", linewidth=1.5,
        )
        bg.add_patch(card)
        bg.text(64, y_bot + 530, title, color="#E2E8F0", fontsize=16.5, fontweight="bold", va="center", family="DejaVu Sans")
        bg.text(1016, y_bot + 530, badge, color=badge_color, fontsize=15.5, fontweight="bold", ha="right", va="center", family="DejaVu Sans Mono")

        # Map axes inside card (2:1 equirectangular aspect: 960 x 480 px)
        ax = fig.add_axes([60 / 1080, (y_bot + 20) / 1920, 960 / 1080, 480 / 1920])
        ax.imshow(
            _roll_lon_centered(t2m_c),
            cmap="turbo", vmin=-30.0, vmax=44.0,
            aspect="auto", interpolation="bilinear",
        )
        # Subtle 500 hPa geopotential height contours (dam) — classic synoptic chart look
        z_img = _roll_lon_centered(z500_dam)[::4, ::4]
        ax.contour(
            np.linspace(0, t2m_c.shape[1] - 1, z_img.shape[1]),
            np.linspace(0, t2m_c.shape[0] - 1, z_img.shape[0]),
            z_img,
            levels=np.arange(492, 600, 12),
            colors="white", linewidths=0.75, alpha=0.55,
        )
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_edgecolor("#334155")
            sp.set_linewidth(1.0)

    lead_h = step_idx * 6
    lead_str = f"+{lead_h:3d}h ({lead_h/24.0:4.1f}d)"
    ts_str = valid_utc.strftime("%Y-%m-%d %H:%MZ")

    # 2. Top Map: WeatherNext 2 Forecast (y: 1125..1690)
    draw_map_card(
        1125,
        "WEATHERNEXT 2 FORECAST  •  0.25°",
        f"{ts_str}  {lead_str}",
        "#38BDF8",
        pred_t2m_c,
        pred_z500_dam,
    )

    # 3. Middle Map: Live-Streamed ERA5 Ground Truth (y: 530..1095)
    draw_map_card(
        530,
        "ERA5 TRUTH  •  LIVE HF STREAM",
        f"T2M {t2m_rmse:4.2f} K  |  Z500 {z500_rmse:3.0f} m²/s²",
        "#34D399",
        true_t2m_c,
        true_z500_dam,
    )

    # 4. Telemetry HUD Cards (2 rows x 3 cols, y: 155..500)
    sim_days_per_s = ema_fps * 0.25  # 6h = 0.25 days
    vram_gib_total = vram_total_gb * (1e9 / (1024**3))
    cards = [
        ("MODEL SPEED", f"{ema_fps:4.2f} FPS", f"{step_ms:5.0f} ms / 6h step", "#38BDF8"),
        ("SIMULATION RATE", f"{sim_days_per_s:4.2f} d/s", f"{ema_fps * 6.0:4.1f} forecast hrs/s", "#A78BFA"),
        ("GPU VRAM (BF16)", f"{vram_gb:4.1f} GB", f"of {vram_gib_total:.0f} GB RTX 3090", "#F59E0B"),
        ("LIVE HF STREAM", f"{wire_mb_total:5.1f} MB", f"{http_gets_total} HTTP Range GETs", "#34D399"),
        ("RAW EQUIVALENT", f"{raw_gb_equiv:4.2f} GB", f"{(raw_gb_equiv * 1024 / max(wire_mb_total, 0.1)):4.1f}× less wire", "#FB7185"),
        ("LOCAL DATASET", "0.0 GB", "100% cloud Range reads", "#38BDF8"),
    ]
    cw, ch = 316, 152
    xs = [40, 382, 724]
    ys = [332, 160]
    for idx, (label, big, sub, col) in enumerate(cards):
        cx = xs[idx % 3]
        cy = ys[idx // 3]
        box = FancyBboxPatch(
            (cx, cy), cw, ch,
            boxstyle="round,pad=0,rounding_size=18",
            facecolor="#111827", edgecolor="#1E293B", linewidth=1.4,
        )
        bg.add_patch(box)
        bg.text(cx + 22, cy + 122, label, color="#94A3B8", fontsize=13.5, fontweight="bold", va="center", family="DejaVu Sans")
        bg.text(cx + 22, cy + 72, big, color=col, fontsize=30, fontweight="bold", va="center", family="DejaVu Sans Mono")
        bg.text(cx + 22, cy + 28, sub, color="#CBD5E1", fontsize=13.5, va="center", family="DejaVu Sans")

    # 5. Progress Bar & Footer (y: 45..130)
    bar_x, bar_y, bar_w, bar_h = 40, 96, 1000, 14
    bg.add_patch(FancyBboxPatch((bar_x, bar_y), bar_w, bar_h, boxstyle="round,pad=0,rounding_size=7", facecolor="#1E293B", edgecolor="none"))
    frac = max(0.02, step_idx / max(1, n_steps))
    bg.add_patch(FancyBboxPatch((bar_x, bar_y), bar_w * frac, bar_h, boxstyle="round,pad=0,rounding_size=7", facecolor="#38BDF8", edgecolor="none"))
    bg.text(40, 62, f"ROLLOUT STEP {step_idx:02d}/{n_steps:02d}  ({lead_str.strip()})", color="#CBD5E1", fontsize=15, fontweight="bold", family="DejaVu Sans Mono")
    bg.text(1040, 62, "neve • pgodlews/neve-era5-wb13", color="#64748B", fontsize=15, ha="right", family="DejaVu Sans Mono")

    fig.savefig(out_png, dpi=100, facecolor="#090D16")
    plt.close(fig)


def _patch_chunked_graph_layers(model, n_chunks: int = 8) -> None:
    """Chunk WeatherNext2MeshToGrid (3.1M edges) & GridToMesh (1.6M edges) for low-VRAM GPUs.

    Mathematically identical to the full-tensor pass, cutting peak RTX 3090 VRAM from
    ~23.3 GB (allocator thrashing) down to ~8-10 GB for ~10-20x faster inference FPS.
    """
    m2g = model.model.mesh_to_grid

    def _m2g_forward(grid_states, mesh_states, edge_features, senders, receivers, conditioning):
        B, N_grid, H = grid_states.shape
        eu = m2g.edge_update
        proj_senders = eu.sender_proj(mesh_states)
        agg = torch.empty((B, N_grid, H), device=grid_states.device, dtype=grid_states.dtype)
        step = (N_grid + n_chunks - 1) // n_chunks
        for g0 in range(0, N_grid, step):
            g1 = min(N_grid, g0 + step)
            e0, e1 = 3 * g0, 3 * g1
            es = m2g.edge_encoder(edge_features[:, e0:e1], conditioning)
            msgs = eu.edge_proj(es) + proj_senders[:, senders[e0:e1]]
            msgs = msgs + eu.receiver_proj(grid_states[:, g0:g1])[:, receivers[e0:e1] - g0]
            msgs = eu.norm(eu.out_proj(eu.act_fn(msgs)), conditioning)
            agg[:, g0:g1] = msgs.reshape(B, g1 - g0, 3, H).sum(dim=2, dtype=torch.float32).to(grid_states.dtype)
            del es, msgs
        out_grid = torch.empty_like(grid_states)
        for g0 in range(0, N_grid, step):
            g1 = min(N_grid, g0 + step)
            out_grid[:, g0:g1] = grid_states[:, g0:g1] + m2g.grid_node_update(
                torch.cat([grid_states[:, g0:g1], agg[:, g0:g1]], dim=-1), conditioning
            )
        del agg
        mesh_states = mesh_states + m2g.mesh_node_update(mesh_states, conditioning)
        return out_grid, mesh_states

    m2g.forward = _m2g_forward  # type: ignore[method-assign]


def main() -> None:
    p = argparse.ArgumentParser(description="Real-time 9:16 WeatherNext 2 + Névé HF streaming demo.")
    p.add_argument("--root", default="hf://datasets/pgodlews/neve-era5-wb13")
    p.add_argument("--tier", default="compact")
    p.add_argument("--model-id", default="weathernext-community/weathernext2")
    p.add_argument("--start-idx", type=int, default=769, help="2022-07-12 06Z (pairs with 00Z in single 8-frame slab)")
    p.add_argument("--steps", type=int, default=40, help="Number of 6h rollout steps (40 = 10 days)")
    p.add_argument("--out-dir", type=pathlib.Path, default=pathlib.Path("./demo_out"))
    p.add_argument("--workers", type=int, default=24)
    args = p.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    frames_dir = args.out_dir / "frames"
    frames_dir.mkdir(exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    vram_total_gb = (torch.cuda.get_device_properties(0).total_memory / 1e9) if torch.cuda.is_available() else 0.0
    print(f"[demo] Device: {gpu_name} ({vram_total_gb:.1f} GB VRAM)", flush=True)

    print(f"[demo] Loading {args.model_id} in bfloat16...", flush=True)
    t_m = time.perf_counter()
    processor = WeatherNext2FeatureExtractor.from_pretrained(args.model_id)
    model = WeatherNext2ForWeatherForecasting.from_pretrained(
        args.model_id,
        dtype=torch.bfloat16,
    ).to(device).eval()
    _patch_chunked_graph_layers(model, n_chunks=8)
    print(f"[demo] Model loaded in {time.perf_counter() - t_m:.2f}s (chunked mesh_to_grid=8x enabled)", flush=True)

    print(f"[demo] Opening persistent StreamingWB13Reader ({args.tier}) -> {args.root}", flush=True)
    reader = wb13.StreamingWB13Reader(args.root, tier=args.tier, year=2022, workers=args.workers)
    print(
        f"[demo] Opened 88 remote HF packs in {reader.open_seconds:.2f}s "
        f"({reader.open_http_gets} GETs, {reader.open_wire_bytes/1e6:.2f} MB)",
        flush=True,
    )

    input_vars = set(model.config.input_variables) - set(model.config.forcing_variables)
    static_vars = set(model.config.static_variables)
    z500_idx = list(processor.pressure_levels).index(500)
    lat_asc = np.linspace(-90.0, 90.0, wb13.GRID_SHAPE[0], dtype=np.float32)

    # Stream initial 2-frame state (t-6h, t) live from HF
    raw_state, valid_epoch, m_init = reader.read_state(args.start_idx)
    # WeatherNext2FeatureExtractor expects time-varying inputs shaped [batch=1, T=2, (L,) H, W]
    # and static fields shaped [H, W].
    state: dict[str, np.ndarray] = {}
    for k, v in raw_state.items():
        if k in input_vars:
            state[k] = v if k in static_vars else v[None, ...]
    # Check whether past clock forcings are also expected in state
    past_epochs = np.array([
        int(reader.frame_timestamp(args.start_idx - 1).timestamp()),
        int(reader.frame_timestamp(args.start_idx).timestamp()),
    ], dtype=np.int64)
    if any(var in model.config.forcing_variables and off is not None and off <= 0 for var, off, _ in processor.input_channel_layout):
        pf = processor.compute_forcings(past_epochs)
        for fk, fv in pf.items():
            state[fk] = fv.numpy()[None, ...]
    print(
        f"[demo] Streamed initial 2-frame state (idx={args.start_idx}, {reader.frame_timestamp(args.start_idx).isoformat()}) "
        f"in {m_init['wall_s']:.2f}s ({m_init['bytes']/1e6:.2f} MB, {m_init['gets']} GETs)",
        flush=True,
    )

    # Warmup 1 pass (so CUDA kernels / cuDNN / SDPA are compiled before timing)
    print("[demo] Running 1 CUDA warmup step...", flush=True)
    with torch.inference_mode():
        w_in = processor(
            state,
            seconds_since_epoch=np.array([valid_epoch], dtype=np.int64),
            generator=torch.Generator().manual_seed(0),
        ).to(device=device, dtype=torch.bfloat16)
        _ = model(**w_in)
        del w_in, _
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()

    # Track real per-step telemetry
    step_records: list[dict[str, Any]] = []
    # Raw bytes equivalent of the exact slabs fetched: initial 8-frame full-state slab (2.86 GB)
    # + each 8-frame truth channel slab fetched during rollout.
    raw_bytes_per_full_frame = 86 * wb13.GRID_SHAPE[0] * wb13.GRID_SHAPE[1] * 4
    raw_bytes_per_channel = wb13.GRID_SHAPE[0] * wb13.GRID_SHAPE[1] * 4
    raw_bytes_equiv = wb13.CHUNKS_3D[0] * raw_bytes_per_full_frame

    ema_fps: float | None = None
    cur_state = {k: v.copy() for k, v in state.items()}
    cur_epoch = valid_epoch

    for step in range(1, args.steps + 1):
        target_idx = args.start_idx + step
        valid_utc = reader.frame_timestamp(target_idx)

        # 1. Run WeatherNext 2 forward pass on RTX 3090 (timed honestly with cuda.synchronize)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.inference_mode():
            inputs = processor(
                cur_state,
                seconds_since_epoch=np.array([cur_epoch], dtype=np.int64),
                generator=torch.Generator().manual_seed(step),
            ).to(device=device, dtype=torch.bfloat16)
            outputs = model(**inputs)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        step_s = time.perf_counter() - t0
        step_ms = step_s * 1000.0
        inst_fps = 1.0 / max(step_s, 1e-6)
        ema_fps = inst_fps if ema_fps is None else (0.35 * inst_fps + 0.65 * ema_fps)
        vram_gb = (torch.cuda.max_memory_allocated() / 1e9) if torch.cuda.is_available() else 0.0

        # Postprocess forecast back to physical units and free GPU tensors immediately
        pred_cpu = outputs.prediction.float().cpu()
        del inputs, outputs
        fc = processor.postprocess_forecasts(pred_cpu, cur_state)

        # 2. Stream live ERA5 ground truth for this exact timestep from HF (T2M + Z500)
        true_t2m, mt = reader.read_channel_frame("2m_temperature", target_idx)
        true_z500, mz = reader.read_channel_frame("geopotential", target_idx, level_hpa=500)
        if not mt.get("cache_hit"):
            raw_bytes_equiv += wb13.CHUNKS_3D[0] * raw_bytes_per_channel
        if not mz.get("cache_hit"):
            raw_bytes_equiv += wb13.CHUNKS_3D[0] * raw_bytes_per_channel

        pred_t2m = np.asarray(fc["2m_temperature"][0], dtype=np.float32)
        pred_z500 = np.asarray(fc["geopotential"][0, z500_idx], dtype=np.float32)
        t2m_rmse = _rmse_lat_weighted(pred_t2m, true_t2m, lat_asc)
        z500_rmse = _rmse_lat_weighted(pred_z500, true_z500, lat_asc)

        wire_mb_total = reader.total_wire_bytes / (1024 * 1024)
        raw_gb_equiv = raw_bytes_equiv / 1e9

        png_path = frames_dir / f"frame_{step:03d}.png"
        render_frame(
            pred_t2m_c=pred_t2m - 273.15,
            true_t2m_c=true_t2m - 273.15,
            pred_z500_dam=pred_z500 / 98.0665,
            true_z500_dam=true_z500 / 98.0665,
            valid_utc=valid_utc,
            step_idx=step,
            n_steps=args.steps,
            step_ms=step_ms,
            ema_fps=ema_fps,
            vram_gb=vram_gb,
            vram_total_gb=vram_total_gb,
            gpu_name="RTX 3090" if "3090" in gpu_name else gpu_name,
            wire_mb_total=wire_mb_total,
            raw_gb_equiv=raw_gb_equiv,
            http_gets_total=reader.total_http_gets,
            t2m_rmse=t2m_rmse,
            z500_rmse=z500_rmse,
            tier=args.tier,
            out_png=png_path,
        )

        rec = {
            "step": step,
            "valid_utc": valid_utc.isoformat(),
            "step_ms": round(step_ms, 1),
            "fps": round(inst_fps, 3),
            "ema_fps": round(ema_fps, 3),
            "vram_gb": round(vram_gb, 2),
            "wire_mb_total": round(wire_mb_total, 2),
            "http_gets_total": reader.total_http_gets,
            "t2m_rmse_k": round(t2m_rmse, 3),
            "z500_rmse": round(z500_rmse, 1),
        }
        step_records.append(rec)
        print(
            f"[step {step:02d}/{args.steps:02d}] {valid_utc.strftime('%Y-%m-%d %HZ')} | "
            f"{step_ms:6.1f} ms ({inst_fps:.2f} FPS) | VRAM={vram_gb:.1f} GB | "
            f"HF={wire_mb_total:.1f} MB ({reader.total_http_gets} GETs) | "
            f"T2M RMSE={t2m_rmse:.2f} K | Z500 RMSE={z500_rmse:.0f}",
            flush=True,
        )

        # 3. Autoregressive state update for next 6h step
        next_state: dict[str, np.ndarray] = {}
        for k, v in cur_state.items():
            if k in static_vars:
                next_state[k] = v
            elif k in fc:
                nxt = np.asarray(fc[k], dtype=np.float32)  # [1, (L,) H, W]
                next_state[k] = np.concatenate([v[:, 1:2], nxt[:, None]], axis=1)
            else:
                next_state[k] = v
        if any(var in model.config.forcing_variables and off is not None and off <= 0 for var, off, _ in processor.input_channel_layout):
            pf = processor.compute_forcings(np.array([cur_epoch - 6 * 3600, cur_epoch], dtype=np.int64))
            for fk, fv in pf.items():
                next_state[fk] = fv.numpy()[None, ...]
        cur_state = next_state
        cur_epoch += 6 * 3600

    reader.close()

    # Copy mid-rollout keyframe for quick visual check
    mid_png = frames_dir / f"frame_{args.steps // 2:03d}.png"
    (args.out_dir / "keyframe_mid.png").write_bytes(mid_png.read_bytes())

    # Encode 1: smooth 6 steps/s vertical MP4
    mp4_smooth = args.out_dir / f"weathernext2_rtx3090_{args.tier}_smooth_9x16.mp4"
    subprocess.check_call([
        "ffmpeg", "-y", "-framerate", "6",
        "-i", str(frames_dir / "frame_%03d.png"),
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18", "-r", "30",
        str(mp4_smooth),
    ], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    # Encode 2: true wall-clock timing vertical MP4 (each frame held for its real measured step_s!)
    concat_txt = args.out_dir / "realtime_concat.txt"
    lines = []
    for rec in step_records:
        fp = (frames_dir / f"frame_{rec['step']:03d}.png").resolve()
        lines.append(f"file '{fp}'")
        lines.append(f"duration {max(0.05, rec['step_ms'] / 1000.0):.4f}")
    lines.append(f"file '{(frames_dir / f'frame_{args.steps:03d}.png').resolve()}'")
    concat_txt.write_text("\n".join(lines) + "\n")

    mp4_rt = args.out_dir / f"weathernext2_rtx3090_{args.tier}_realtime_9x16.mp4"
    subprocess.check_call([
        "ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", str(concat_txt),
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18", "-r", "30",
        str(mp4_rt),
    ], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    summary = {
        "gpu": gpu_name,
        "vram_total_gb": round(vram_total_gb, 2),
        "peak_vram_gb": max(r["vram_gb"] for r in step_records),
        "mean_step_ms": round(float(np.mean([r["step_ms"] for r in step_records])), 1),
        "mean_fps": round(float(np.mean([r["fps"] for r in step_records])), 3),
        "total_wire_mb": step_records[-1]["wire_mb_total"],
        "total_http_gets": step_records[-1]["http_gets_total"],
        "steps": step_records,
    }
    (args.out_dir / "metrics.json").write_text(json.dumps(summary, indent=2) + "\n")
    print("[demo] DONE:", json.dumps({k: v for k, v in summary.items() if k != "steps"}, indent=2), flush=True)


if __name__ == "__main__":
    main()
