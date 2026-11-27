"""Vista rápida (sólo lectura) de la campaña mientras se adquiere.

NO es el análisis del artículo: estadísticos simples por sesión para vigilar la
campaña. Lee únicamente sesiones terminadas (``planner.DONE_STATUSES``), sólo
los canales necesarios, y guarda un caché incremental en
``data/derived/quicklook_stats.csv`` (nunca escribe en ``data/raw``).

Exposición por píxel
--------------------
La O3D303 usa doble exposición (p. ej. 45 / 2266 us). Los bits [5:4] de
confianza no la indican en este firmware, así que se infiere con el cociente
``amplitude / norm_amplitude``: ~2.5 en exposición larga, ~0.06 en corta.
Umbral: ``SHORT_RATIO_THRESHOLD``.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import h5py
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from itof_acquisition.planner import campaign_slots

SHORT_RATIO_THRESHOLD = 0.5
DEFAULT_OFFSETS_MM = {"ruler_wall_offset_mm": 31.0, "camera_lens_offset_mm": 5.2}
CACHE_VERSION = 1

# Paleta de referencia (skill dataviz), modo claro.
INK, INK2, MUTED, GRID, SURFACE = "#0b0b0b", "#52514e", "#8a8984", "#e6e5e0", "#fcfcfb"
C_LONG, C_SHORT = "#2a78d6", "#eb6834"          # slot 1 / slot 2
C_CHAR, C_VAL = "#2a78d6", "#eb6834"
SEQ_CMAP = "Blues"


@dataclass
class Window:
    """Ventana central (px) donde se calculan los estadísticos."""
    half_h: int = 40
    half_w: int = 50

    def slices(self, H: int, W: int) -> tuple[slice, slice]:
        return (slice(H // 2 - self.half_h, H // 2 + self.half_h),
                slice(W // 2 - self.half_w, W // 2 + self.half_w))


def _offsets(meta: dict[str, Any]) -> tuple[float, str]:
    extra = meta.get("request", {}).get("extra", {}) or {}
    total, src = 0.0, []
    for key, default in DEFAULT_OFFSETS_MM.items():
        if key in extra:
            total += float(extra[key]); src.append(f"{key}=meta")
        else:
            total += default; src.append(f"{key}=default")
    return total, ",".join(src)


def session_stats(path: Path, *, campaign: str, window: Window = Window(),
                  char_step: int = 5) -> dict[str, Any]:
    meta = json.loads((path / "metadata.json").read_text(encoding="utf-8"))
    req = meta["request"]
    step = char_step if campaign == "characterization" else 1
    with h5py.File(path / "frames.h5", "r") as f:
        n = int(f["session/committed_frames"][()])
        H, W = f["frames/z"].shape[1:]
        r, c = window.slices(H, W)
        z = f["frames/z"][0:n:step, r, c].astype(np.float32)
        conf = f["frames/confidence"][0:n:step, r, c]
        k = min(n, 60)
        amp = np.median(f["frames/amplitude"][:k, r, c].astype(np.float32), axis=0)
        namp = np.median(f["frames/norm_amplitude"][:k, r, c].astype(np.float32), axis=0)
        temp = f["frames/illumination_temp_c"][:n].astype(float)
    z[(conf & 1) == 1] = np.nan
    short = (amp / np.maximum(namp, 1e-6)) < SHORT_RATIO_THRESHOLD
    pix_mean = np.nanmean(z, axis=0)
    pix_sd = np.nanstd(z, axis=0, ddof=1)
    series = np.nanmean(z.reshape(len(z), -1), axis=1)
    gt = float(req["ground_truth_mm"])
    off, off_src = _offsets(meta)

    def regime(mask):
        if mask.sum() < 20:
            return np.nan, np.nan, np.nan
        return (float(np.nanmedian(pix_sd[mask])), float(np.nanmedian(pix_mean[mask]) - gt),
                float(np.nanmedian(amp[mask])))

    sd_l, b_l, a_l = regime(~short)
    sd_s, b_s, a_s = regime(short)
    return {
        "cache_version": CACHE_VERSION, "session_path": _path_key(path), "end_utc": meta.get("end_utc"),
        "campaign": campaign, "measurement_id": req["measurement_id"], "repetition": req["repetition"],
        "ground_truth_mm": gt, "gt_source": (req.get("extra") or {}).get("ground_truth_source", "unspecified"),
        "offset_total_mm": off, "offset_source": off_src, "start_utc": meta.get("start_utc"),
        "frames_used": int(len(z)), "frame_step": step, "pct_short": float(100 * short.mean()),
        "bias_raw_mm": float(np.nanmedian(pix_mean) - gt),
        "bias_corr_mm": float(np.nanmedian(pix_mean) - gt - off),
        "sigma_long_mm": sd_l, "sigma_short_mm": sd_s, "bias_long_raw_mm": b_l, "bias_short_raw_mm": b_s,
        "amp_long": a_l, "amp_short": a_s,
        "window_mean_sd_mm": float(np.nanstd(series, ddof=1)),
        "invalid_pct": float(100 * np.isnan(z).mean()),
        "temp_start_c": float(temp[0]), "temp_end_c": float(temp[-1]),
        "temp_mean_c": float(temp.mean()),
    }


def _path_key(path) -> str:
    """Ruta absoluta normalizada (Windows: sin distinguir mayúsculas, p. ej. 'c:' vs 'C:')."""
    return os.path.normcase(os.path.abspath(str(path)))


def update_stats(root: Path, *, cache: Path | None = None, window: Window = Window(),
                 verbose: bool = True) -> pd.DataFrame:
    """Calcula sólo las sesiones nuevas o re-adquiridas y devuelve la tabla completa."""
    root = Path(root)
    cache = Path(cache or root / "data" / "derived" / "quicklook_stats.csv")
    old = pd.read_csv(cache) if cache.exists() else pd.DataFrame()
    if not old.empty and (old.get("cache_version", pd.Series([0])) != CACHE_VERSION).any():
        old = pd.DataFrame()
    if not old.empty:
        old["session_path"] = old.session_path.map(_path_key)
        old = old.drop_duplicates("session_path", keep="last")
    known = {} if old.empty else dict(zip(old.session_path, old.end_utc))
    rows, new = [], 0
    for s in campaign_slots(root / "data"):
        if not s.done:
            continue
        meta_end = json.loads((s.path / "metadata.json").read_text(encoding="utf-8")).get("end_utc")
        if known.get(_path_key(s.path)) == meta_end:
            continue
        rows.append(session_stats(s.path, campaign=s.spec.campaign, window=window))
        new += 1
        if verbose:
            print(f"  + {s.spec.measurement_id} rep_{s.repetition:02d}", flush=True)
    df = pd.concat([old[~old.session_path.isin([r["session_path"] for r in rows])] if not old.empty else old,
                    pd.DataFrame(rows)], ignore_index=True)
    df = df.sort_values(["measurement_id", "repetition"]).reset_index(drop=True)
    cache.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(cache, index=False)
    if verbose:
        print(f"{new} sesiones nuevas; {len(df)} en total -> {cache}")
    return df


# ----------------------------------------------------------------------------- gráficas

def _style(ax, title=None, xlabel=None, ylabel=None):
    ax.set_facecolor(SURFACE)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(MUTED)
    ax.tick_params(colors=INK2, labelsize=9)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    if title:
        ax.set_title(title, loc="left", color=INK, fontsize=11)
    if xlabel:
        ax.set_xlabel(xlabel, color=INK2, fontsize=9)
    if ylabel:
        ax.set_ylabel(ylabel, color=INK2, fontsize=9)


def _fig(nrows=1, ncols=1, w=11, h=4.2, **kw):
    fig, axes = plt.subplots(nrows, ncols, figsize=(w, h), facecolor=SURFACE, **kw)
    return fig, axes


def plot_sigma_vs_distance(df: pd.DataFrame):
    """σ temporal por píxel (mediana en la ventana) vs distancia, separado por exposición."""
    fig, ax = _fig(w=8, h=4.6)
    for col, color, marker, label in (("sigma_long_mm", C_LONG, "o", "exposición larga"),
                                      ("sigma_short_mm", C_SHORT, "s", "exposición corta")):
        d = df.dropna(subset=[col])
        ax.scatter(d.ground_truth_mm, d[col], s=36, color=color, marker=marker, alpha=0.75,
                   edgecolors=SURFACE, linewidths=1.5, label=label, zorder=3)
        med = d.groupby("ground_truth_mm")[col].median()
        ax.plot(med.index, med.values, color=color, linewidth=2, zorder=2)
        if len(med):
            ax.annotate(label, (med.index[-1], med.values[-1]), xytext=(6, 0), textcoords="offset points",
                        color=INK2, fontsize=9, va="center")
    ax.set_yscale("log")
    from matplotlib.ticker import FixedLocator, NullLocator, ScalarFormatter
    ax.yaxis.set_major_locator(FixedLocator([3, 4, 5, 7, 10, 15, 20, 30, 50, 70, 100]))
    ax.yaxis.set_minor_locator(NullLocator())
    ax.yaxis.set_major_formatter(ScalarFormatter())
    _style(ax, "Ruido temporal por píxel vs distancia", "GT [mm]", "σ temporal [mm] (escala log)")
    ax.legend(frameon=False, fontsize=9, labelcolor=INK2, loc="upper left")
    fig.tight_layout()
    return fig


def plot_bias_vs_distance(df: pd.DataFrame):
    fig, ax = _fig(w=8, h=4.6)
    for camp, color, marker, label in (("characterization", C_CHAR, "o", "caracterización"),
                                       ("validation", C_VAL, "D", "validación")):
        d = df[df.campaign == camp]
        ax.scatter(d.ground_truth_mm, d.bias_corr_mm, s=36, color=color, marker=marker, alpha=0.75,
                   edgecolors=SURFACE, linewidths=1.5, label=label, zorder=3)
    ax.axhline(0, color=MUTED, linewidth=1)
    _style(ax, "Sesgo corregido por desfases (Z − GT − 36.2 mm)", "GT [mm]", "sesgo [mm]")
    ax.legend(frameon=False, fontsize=9, labelcolor=INK2)
    fig.tight_layout()
    return fig


def plot_bias_vs_temperature(df: pd.DataFrame):
    """Small multiples: una medición por panel, sesgo vs temperatura de iluminación."""
    mids = list(df.measurement_id.unique())
    ncols = min(5, len(mids)); nrows = int(np.ceil(len(mids) / ncols))
    fig, axes = _fig(nrows, ncols, w=2.6 * ncols, h=2.5 * nrows, sharey=False, squeeze=False)
    for ax, mid in zip(axes.flat, mids):
        d = df[df.measurement_id == mid]
        color = C_CHAR if d.campaign.iloc[0] == "characterization" else C_VAL
        ax.scatter(d.temp_mean_c, d.bias_corr_mm, s=22, color=color, edgecolors=SURFACE, linewidths=1, zorder=3)
        title = f"{mid} · {d.ground_truth_mm.iloc[0]:g} mm"
        if len(d) >= 3 and d.temp_mean_c.std() > 0.2:
            k, b = np.polyfit(d.temp_mean_c, d.bias_corr_mm, 1)
            xs = np.array([d.temp_mean_c.min(), d.temp_mean_c.max()])
            ax.plot(xs, k * xs + b, color=INK2, linewidth=1.2)
            title += f"\n{k:+.2f} mm/°C"
        _style(ax, title)
        ax.title.set_fontsize(9)
    for ax in axes.flat[len(mids):]:
        ax.set_visible(False)
    fig.supxlabel("temperatura de iluminación media [°C]", color=INK2, fontsize=9)
    fig.supylabel("sesgo corregido [mm]", color=INK2, fontsize=9)
    fig.tight_layout()
    return fig


def plot_validation_timeline(df: pd.DataFrame):
    """Por medición de validación: sesgo y temperatura a lo largo de las repeticiones (dos gráficas)."""
    v = df[df.campaign == "validation"]
    mids = list(v.measurement_id.unique())
    if not mids:
        return None
    fig, axes = _fig(2, len(mids), w=3.2 * len(mids), h=5.2, sharex="col", squeeze=False)
    for j, mid in enumerate(mids):
        d = v[v.measurement_id == mid]
        axes[0, j].plot(d.repetition, d.bias_corr_mm, color=C_VAL, linewidth=2, marker="o", markersize=4)
        _style(axes[0, j], f"{mid} · {d.ground_truth_mm.iloc[0]:g} mm", None, "sesgo [mm]" if j == 0 else None)
        axes[1, j].plot(d.repetition, d.temp_start_c, color=INK2, linewidth=2, marker="o", markersize=4)
        _style(axes[1, j], None, "repetición", "T inicio [°C]" if j == 0 else None)
    fig.tight_layout()
    return fig


def between_within_table(df: pd.DataFrame) -> pd.DataFrame:
    """Dispersión de medias entre sesiones vs la esperada por el ruido dentro de cada sesión."""
    v = df[df.campaign == "validation"]
    g = v.groupby("measurement_id").agg(
        n=("repetition", "size"), gt_mm=("ground_truth_mm", "first"),
        sd_between_mm=("bias_raw_mm", "std"), within_mean_sd=("window_mean_sd_mm", "median"),
        frames=("frames_used", "median"), T_min=("temp_start_c", "min"), T_max=("temp_end_c", "max"))
    g["sd_expected_mm"] = g.within_mean_sd / np.sqrt(g.frames)
    g["ratio"] = g.sd_between_mm / g.sd_expected_mm
    return g.drop(columns=["within_mean_sd"]).round(3)


def plot_session_maps(session: Path, frames: int = 300):
    """Mapas de una sesión: exposición por píxel, amplitud normalizada y σ temporal."""
    session = Path(session)
    with h5py.File(session / "frames.h5", "r") as f:
        n = int(f["session/committed_frames"][()])
        k = min(n, frames)
        z = f["frames/z"][:k].astype(np.float32)
        conf = f["frames/confidence"][:k]
        amp = np.median(f["frames/amplitude"][:min(k, 60)].astype(np.float32), axis=0)
        namp = np.median(f["frames/norm_amplitude"][:min(k, 60)].astype(np.float32), axis=0)
    z[(conf & 1) == 1] = np.nan
    sd = np.nanstd(z, axis=0, ddof=1)
    short = (amp / np.maximum(namp, 1e-6)) < SHORT_RATIO_THRESHOLD
    fig, axes = _fig(1, 3, w=13, h=3.9)
    from matplotlib.colors import ListedColormap
    im0 = axes[0].imshow(short, cmap=ListedColormap([C_LONG, C_SHORT]), vmin=0, vmax=1, interpolation="nearest")
    axes[0].set_title(f"Exposición por píxel ({100 * short.mean():.0f}% corta)", loc="left", color=INK, fontsize=10)
    cb = fig.colorbar(im0, ax=axes[0], ticks=[0.25, 0.75], fraction=0.046)
    cb.ax.set_yticklabels(["larga", "corta"], color=INK2, fontsize=8)
    im1 = axes[1].imshow(namp, cmap=SEQ_CMAP, interpolation="nearest")
    axes[1].set_title("Amplitud normalizada", loc="left", color=INK, fontsize=10)
    fig.colorbar(im1, ax=axes[1], fraction=0.046).ax.tick_params(colors=INK2, labelsize=8)
    vmax = np.nanpercentile(sd, 98)
    im2 = axes[2].imshow(sd, cmap=SEQ_CMAP, vmin=0, vmax=vmax, interpolation="nearest")
    axes[2].set_title(f"σ temporal [mm] ({k} frames)", loc="left", color=INK, fontsize=10)
    fig.colorbar(im2, ax=axes[2], fraction=0.046).ax.tick_params(colors=INK2, labelsize=8)
    H, W = short.shape
    r, c = Window().slices(H, W)
    for ax in axes:
        ax.add_patch(plt.Rectangle((c.start, r.start), c.stop - c.start, r.stop - r.start,
                                   fill=False, edgecolor=INK, linewidth=1, linestyle="--"))
        ax.set_xticks([]); ax.set_yticks([])
    fig.suptitle(f"{session.parent.name}/{session.name}  (rectángulo = ventana de estadísticos)",
                 x=0.01, ha="left", color=INK2, fontsize=9)
    fig.tight_layout()
    return fig


def latest_session(df: pd.DataFrame) -> Path | None:
    """Sesión terminada más reciente (por ``end_utc``)."""
    if df.empty:
        return None
    return Path(df.sort_values("end_utc").session_path.iloc[-1])


def progress_summary(root: Path) -> pd.DataFrame:
    from itof_acquisition.planner import progress_table
    t = pd.DataFrame(progress_table(Path(root) / "data"))
    t["avance"] = t.done.astype(str) + "/" + t.total.astype(str)
    return t[["measurement_id", "campaign", "nominal_distance_mm", "avance", "blocked"]]
