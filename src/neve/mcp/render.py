"""Pictures for the MCP tools: maps, curves, film strips and animations (matplotlib,
Agg backend). Small on purpose: about 900 x 600 pixels, PNG of a few tens of kB."""
import functools
import io
import shutil
import threading

import numpy as np

from . import data, landmask

CMAPS = {"t2m": "RdYlBu_r", "d2m": "RdYlBu_r", "skt": "RdYlBu_r", "sst": "RdYlBu_r",
         "msl": "viridis", "i10fg": "magma_r", "ws10": "viridis", "ws100": "viridis",
         "u10": "RdBu_r", "v10": "RdBu_r", "u100": "RdBu_r", "v100": "RdBu_r",
         "tcwv": "YlGnBu", "cape": "YlOrRd", "ssrd": "inferno", "sd": "Blues", "swh": "viridis"}
CREDIT = "Névé ERA5 (CC BY 4.0). Contains modified Copernicus Climate Change Service information."


# pyplot keeps global state and is not documented as thread-safe; tools render outside
# the server's data lock, so drawing is serialised here.
LOCK = threading.RLock()


def locked(fn):
    @functools.wraps(fn)
    def run(*a, **k):
        with LOCK:
            return fn(*a, **k)
    return run


def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def _land(lats, lons):
    m = landmask.load()
    yi = np.round((90 - np.asarray(lats)) * 4).astype(int)
    xi = np.round(np.asarray(lons) % 360 * 4).astype(int) % 1440
    return m[np.ix_(yi, xi)]


def _coast(ax, lats, xs, lons):
    land = _land(lats, lons).astype(float)
    if land.any() and not land.all():
        ax.contour(xs, lats, land, levels=[0.5], colors="k", linewidths=0.6)


def _extent(ax, lats, xs):
    ax.set_xlim(xs.min(), xs.max())
    ax.set_ylim(lats.min(), lats.max())
    ax.set_aspect(1 / max(0.2, np.cos(np.radians(np.mean(lats)))))
    ax.set_xlabel("longitude (°E)")
    ax.set_ylabel("latitude (°N)")


def note(var, profile):
    lab, _, sc = data.display(var)
    return f"profile {profile}: each value within ±{data.bound(var, profile) * sc:g} {lab} of ERA5"


def png(fig):
    b = io.BytesIO()
    fig.savefig(b, format="png", dpi=100)
    _plt().close(fig)
    return b.getvalue()


@locked
def field_png(var, profile, field, lats, lons, west, title, vmin=None, vmax=None, cmap=None,
              unit_label=None, contour_hpa=False, track=None, diverging=False, cbar_label=None):
    """One map. `field` in native units (converted to display units here) unless
    unit_label is given (then shown as is)."""
    plt = _plt()
    xs = data.plot_lons(lons, west)
    if unit_label is None:
        unit_label, conv, _ = data.display(var)
        f = conv(field)
    else:
        f = np.asarray(field)
    if diverging:
        lim = float(np.nanmax(np.abs(f))) if np.isfinite(f).any() else 1.0
        vmin, vmax, cmap = -lim, lim, cmap or "RdBu_r"
    ratio = (lats.max() - lats.min()) / max(1e-6, (xs.max() - xs.min()) * np.cos(np.radians(np.mean(lats))))
    fig, ax = plt.subplots(figsize=(9, float(np.clip(7.2 * ratio + 1.3, 3.4, 7.0))), layout="constrained")
    fig.get_layout_engine().set(h_pad=0.15)
    m = ax.pcolormesh(xs, lats, f, shading="nearest", cmap=cmap or CMAPS.get(var, "viridis"),
                      vmin=vmin, vmax=vmax)
    if contour_hpa and np.isfinite(f).any():
        lo, hi = np.nanmin(f), np.nanmax(f)
        step = 4 if hi - lo > 20 else 2
        cs = ax.contour(xs, lats, f, levels=np.arange(np.floor(lo / step) * step, hi + step, step),
                        colors="w", linewidths=0.5)
        ax.clabel(cs, fontsize=6, fmt="%d")
    _coast(ax, lats, xs, lons)
    if track:
        tx = [data.plot_lons(r["lon"], west) for r in track]
        ty = [r["lat"] for r in track]
        ax.plot(tx, ty, "-", color="cyan", lw=1.5)
        sc = ax.scatter(tx, ty, c=[r["msl_hpa"] for r in track], cmap="plasma", s=14, zorder=3,
                        edgecolors="k", linewidths=0.3)
        fig.colorbar(sc, ax=ax, label="track minimum pressure (hPa)", shrink=0.7, location="left")
    _extent(ax, lats, xs)
    fig.colorbar(m, ax=ax, label=cbar_label or f"{data.long_name(var)} ({unit_label})", shrink=0.8)
    ax.set_title(title, fontsize=11)
    fig.text(0.01, 0.005, f"{note(var, profile)}. {CREDIT}", fontsize=6.5, color="0.3")
    return png(fig)


@locked
def curve_png(title, times, series, footnote):
    """series: list of (label, values, unit, color, axis 0/1). One series labels its
    axis "name (unit)". Several series on one axis share the unit as the label and
    get a legend."""
    plt = _plt()
    import pandas as pd
    t = pd.to_datetime(times)
    fig, ax = plt.subplots(figsize=(9, 4.7), layout="constrained")
    fig.get_layout_engine().set(h_pad=0.12)
    axes = [ax, None]
    grouped = {0: [], 1: []}
    for label, v, unit, color, k in series:
        if k == 1 and axes[1] is None:
            axes[1] = ax.twinx()
        axes[k].plot(t, v, color=color, lw=1.4, label=label)
        grouped[k].append((label, unit, color))
    for k, items in grouped.items():
        if not items:
            continue
        a = axes[k]
        if len(items) == 1:
            label, unit, color = items[0]
            a.set_ylabel(f"{label} ({unit})", color=color)
        else:
            a.set_ylabel(items[0][1])
            a.legend(fontsize=8)
    ax.set_title(title, fontsize=11)
    ax.grid(alpha=0.3)
    fig.autofmt_xdate()
    fig.text(0.01, 0.005, f"{footnote} {CREDIT}", fontsize=6.5, color="0.3")
    return png(fig)


def frames_scale(var, stack):
    _, conv, _ = data.display(var)
    f = conv(stack)
    if not np.isfinite(f).any():
        return 0.0, 1.0
    lo, hi = np.nanpercentile(f, [1, 99.5])
    if var in ("i10fg", "ws10", "ws100", "cape", "tcwv", "ssrd"):
        lo, hi = 0.0, np.nanmax(f)          # the extremes are the point: never clip them
    return float(lo), float(hi) if hi > lo else float(lo + 1)


def _frame(ax, var, f, lats, xs, lons, vmin, vmax, label, contour_hpa=False):
    m = ax.pcolormesh(xs, lats, f, shading="nearest", cmap=CMAPS.get(var, "viridis"), vmin=vmin, vmax=vmax)
    if contour_hpa and np.isfinite(f).any():
        lo, hi = np.nanmin(f), np.nanmax(f)
        ax.contour(xs, lats, f, levels=np.arange(np.floor(lo / 4) * 4, hi + 4, 4), colors="w", linewidths=0.4)
    _coast(ax, lats, xs, lons)
    _extent(ax, lats, xs)
    ax.set_title(label, fontsize=9)
    return m


def label_of(t, step):
    s = str(t)
    return s[:7] if step == "monthly" else s[:10] if step == "daily_mean" else s[:16].replace("T", " ") + " UTC"


def filmstrip_indices(n_frames, n=6, keep=()):
    """Up to n indices into a sequence of `n_frames`, evenly spaced, always including
    the first and the last. Each index in `keep` (the frame of a minimum or a maximum)
    replaces the nearest sample that is not an end or another kept frame, so a short
    strip cannot drop the peak by landing between samples."""
    n_frames = int(n_frames)
    if n_frames <= 0:
        return np.array([], dtype=int)
    n = min(n_frames, max(1, int(n)))
    if n_frames <= n:
        return np.arange(n_frames)
    idx = np.unique(np.linspace(0, n_frames - 1, n).round().astype(int))
    protected = {0, n_frames - 1}
    have = {int(i) for i in idx}
    for raw in keep:
        k = int(raw)
        if k not in range(n_frames):
            continue
        if k in have:
            protected.add(k)
            continue
        candidates = [i for i in have if i not in protected]
        if not candidates:
            continue
        drop = min(candidates, key=lambda i: (abs(i - k), i))
        have.remove(drop)
        have.add(k)
        protected.add(k)
    return np.array(sorted(have), dtype=int)


@locked
def filmstrip_png(var, profile, stack, labels, lats, lons, west, step, n=6):
    """Up to n frames side by side, one colour scale: what the AI sees. Evenly spaced,
    and always including the frame of the minimum and of the maximum."""
    plt = _plt()
    xs = data.plot_lons(lons, west)
    unit, conv, _ = data.display(var)
    vmin, vmax = frames_scale(var, stack)
    keep = []
    if np.isfinite(stack).any():
        span = int(np.prod(stack.shape[1:], dtype=int))
        with np.errstate(invalid="ignore"):
            keep = [int(np.nanargmax(stack)) // span, int(np.nanargmin(stack)) // span]
    idx = filmstrip_indices(len(labels), n, keep)
    cols = min(3, len(idx))
    rows = int(np.ceil(len(idx) / cols))
    fig, axs = plt.subplots(rows, cols, figsize=(3.4 * cols, 2.9 * rows + 0.6), layout="constrained", squeeze=False)
    m = None
    for k, ax in enumerate(axs.flat):
        if k >= len(idx):
            ax.axis("off")
            continue
        i = idx[k]
        m = _frame(ax, var, conv(stack[i]), lats, xs, lons, vmin, vmax, label_of(labels[i], step), var == "msl")
        ax.set_xlabel(""); ax.set_ylabel("")
    fig.colorbar(m, ax=axs, label=f"{data.long_name(var)} ({unit})", shrink=0.8)
    fig.suptitle(f"{data.long_name(var)}: {len(idx)} of {len(labels)} frames", fontsize=10)
    fig.text(0.01, 0.002, f"{note(var, profile)}. {CREDIT}", fontsize=6, color="0.3")
    return png(fig)


@locked
def animation(var, profile, stack, labels, lats, lons, west, step, path, fps=6, fmt="gif"):
    """Write a GIF (Pillow) or MP4 (ffmpeg, if on PATH; else GIF). Returns the path."""
    plt = _plt()
    from matplotlib import animation as anim
    xs = data.plot_lons(lons, west)
    unit, conv, _ = data.display(var)
    vmin, vmax = frames_scale(var, stack)
    fig, ax = plt.subplots(figsize=(7, 5), layout="constrained")
    first = _frame(ax, var, conv(stack[0]), lats, xs, lons, vmin, vmax, "")
    fig.colorbar(first, ax=ax, label=f"{data.long_name(var)} ({unit})", shrink=0.8)
    fig.text(0.01, 0.005, f"{note(var, profile)}. {CREDIT}", fontsize=5.5, color="0.3")

    def draw(i):
        ax.clear()
        _frame(ax, var, conv(stack[i]), lats, xs, lons, vmin, vmax,
               f"{data.long_name(var)}, {label_of(labels[i], step)}", var == "msl")
        return []

    a = anim.FuncAnimation(fig, draw, frames=len(labels), blit=False)
    if fmt == "mp4" and shutil.which("ffmpeg"):
        path = path.with_suffix(".mp4")
        a.save(path, writer=anim.FFMpegWriter(fps=fps, bitrate=900), dpi=90)
    else:
        path = path.with_suffix(".gif")
        a.save(path, writer=anim.PillowWriter(fps=fps), dpi=70)
    plt.close(fig)
    return path
