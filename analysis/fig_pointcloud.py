"""Nube de puntos de la pared antes y después de promediar los frames que indica el modelo.

Uso (desde SSD/):  python -m analysis.fig_pointcloud [ID] [rep] [objetivo_mm]
Por defecto V03, repetición 45 (la misma sesión de la Fig. de mapas de régimen), objetivo 8 mm.

Vista lateral de la ROI: residuo ortogonal de cada punto respecto a un plano de referencia
(ajustado por mínimos cuadrados totales a la media de los 120 frames) contra la coordenada x.
(a) un solo frame; (b) media de N frames, con N = frames_needed(σ̂, objetivo) para el régimen
corto, el más ruidoso. Se compara el RMS medido por régimen con el predicho por
RMS(N) = sqrt(mean σ̂²/N + F_r²).

Salidas: manuscript/figures/fig_pointcloud.pdf y data/derived/pointcloud_fig.json
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import h5py
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from itof_acquisition.config import PROTOCOL  # noqa: E402
from itof_acquisition.noise_model import DEFAULT_MODEL, classify_exposure, frames_needed  # noqa: E402
from itof_acquisition.planner import measurement_path  # noqa: E402

from .paper_figures import C_LONG, C_SHORT, COL_W, FIG, INK2  # noqa: E402
from .plane_averaging import fit_plane  # noqa: E402
from .quicklook import SHORT_RATIO_THRESHOLD, Window  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "derived" / "pointcloud_fig.json"


def main(mid: str = "V03", rep: int = 45, target_mm: float = 8.0) -> None:
    path = measurement_path(ROOT / "data", PROTOCOL[mid]) / f"rep_{rep:02d}" / "frames.h5"
    with h5py.File(path, "r") as f:
        n = int(f["session/committed_frames"][()])
        H, W = f["frames/z"].shape[1:]
        r, c = Window().slices(H, W)
        xyz = np.stack([f[f"frames/{k}"][:n, r, c].astype(np.float64) for k in ("x", "y", "z")], axis=-1)
        conf = f["frames/confidence"][:n, r, c]
        amp_all = f["frames/amplitude"][:n, r, c].astype(np.float32)
        namp_all = f["frames/norm_amplitude"][:n, r, c].astype(np.float32)
    amp, namp = np.median(amp_all[:60], axis=0), np.median(namp_all[:60], axis=0)
    short_k = classify_exposure(amp_all, namp_all)            # régimen de cada píxel en cada frame
    valid = ~((conf & 1) == 1).any(axis=0) & (xyz[..., 2] > 0).all(axis=0)
    short = (amp / np.maximum(namp, 1e-6)) < SHORT_RATIO_THRESHOLD

    mean_cloud = xyz.mean(axis=0)[valid]
    c0, normal, _ = fit_plane(mean_cloud)

    def resid(cloud: np.ndarray) -> np.ndarray:
        return (cloud[valid] - c0) @ normal

    zbar = xyz[..., 2].mean(axis=0)[valid]
    sigma = DEFAULT_MODEL.sigma(zbar, short[valid])           # etiqueta fija, sólo para elegir N
    sigma_k = DEFAULT_MODEL.sigma(np.broadcast_to(zbar, (n, zbar.size)), short_k[:, valid])  # por frame
    floor = np.where(short[valid], DEFAULT_MODEL.floor_short_mm, DEFAULT_MODEL.floor_long_mm)
    need = frames_needed(sigma, target_mm, short[valid])
    N = int(min(np.ceil(np.median(need[short[valid]])), n))

    panels = {"1": resid(xyz[0]), str(N): resid(xyz[:N].mean(axis=0))}
    sv = short[valid]
    stats = {"session": f"{mid} rep {rep}", "target_mm": target_mm, "N": N,
             "frames_needed_long_median": float(np.median(need[~sv])), "panels": {}}
    for k, res in panels.items():
        nk = int(k)
        stats["panels"][k] = {
            reg: {"rms_meas_mm": float(np.sqrt(np.mean(res[m] ** 2))),
                  "rms_pred_mm": float(np.sqrt(np.mean(sigma_k[:nk, m] ** 2) / nk + np.mean(floor[m] ** 2))),
                  "pixels": int(m.sum())}
            for reg, m in (("long", ~sv), ("short", sv))}

    x = mean_cloud[:, 0]
    fig, axes = plt.subplots(2, 1, figsize=(COL_W, 2.55), sharex=True, sharey=True)
    for ax, (k, res), lab in zip(axes, panels.items(), ("(a)", "(b)")):
        ax.scatter(x[sv], res[sv], s=0.6, color=C_SHORT, alpha=0.35, lw=0, rasterized=True)
        ax.scatter(x[~sv], res[~sv], s=0.6, color=C_LONG, alpha=0.6, lw=0, rasterized=True)
        st = stats["panels"][k]
        title = "single frame" if k == "1" else f"mean of N = {k} frames, chosen by the model"
        ax.set_title(f"{lab} {title}", fontsize=8, loc="left")
        txt = (f"RMS short {st['short']['rms_meas_mm']:.1f} mm (model {st['short']['rms_pred_mm']:.1f})\n"
               f"RMS long {st['long']['rms_meas_mm']:.1f} mm (model {st['long']['rms_pred_mm']:.1f})")
        ax.text(0.99, 0.96, txt, transform=ax.transAxes, ha="right", va="top", fontsize=6.5, color=INK2,
                bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="none", alpha=0.85))
        ax.set_ylabel("Distance to\nplane (mm)")
    lim = 1.1 * np.percentile(np.abs(panels["1"]), 99.5)
    axes[0].set_ylim(-lim, lim)
    axes[1].set_xlabel("Lateral position x (mm)")
    handles = [plt.Line2D([], [], ls="", marker="o", ms=3, color=C_LONG, label="long exposure"),
               plt.Line2D([], [], ls="", marker="o", ms=3, color=C_SHORT, label="short exposure")]
    axes[1].legend(handles=handles, loc="lower left", ncol=2, frameon=False, handletextpad=0.2,
                   columnspacing=0.8, fontsize=6.5)
    fig.subplots_adjust(hspace=0.38)
    fig.align_ylabels(axes)
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / "fig_pointcloud.pdf", dpi=300)
    OUT.write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(json.dumps(stats, indent=1))


if __name__ == "__main__":
    a = sys.argv[1:]
    main(a[0] if a else "V03", int(a[1]) if len(a) > 1 else 45, float(a[2]) if len(a) > 2 else 8.0)
