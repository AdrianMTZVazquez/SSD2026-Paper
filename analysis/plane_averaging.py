"""Sesgo y RMSE del plano de la pared en función del número de frames promediados.

Uso (desde SSD/):  python -m analysis.plane_averaging

Para cada sesión de caracterización (3000 frames) y cada N, la sesión se divide
en bloques consecutivos de N frames (hasta MAX_BLOCKS bloques repartidos a lo
largo de la sesión). En cada bloque se promedian x, y, z por píxel, se ajusta un
plano por mínimos cuadrados totales a los píxeles del régimen dominante dentro
de la ROI y se calcula:

    rmse_mm   RMS de los residuos ortogonales al plano (planitud)
    bias_mm   z del plano en el eje óptico (x = y = 0) - GT - desfases (36.2 mm)

Escribe:
    data/derived/plane_averaging.csv           una fila por sesión, N y bloque
    data/derived/plane_averaging_summary.csv   media y desviación por distancia y N
    manuscript/figures/fig_plane_averaging.pdf
"""

from __future__ import annotations

import json
from pathlib import Path

import h5py
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from itof_acquisition.config import PROTOCOL  # noqa: E402
from itof_acquisition.planner import measurement_path  # noqa: E402

from .paper_figures import C_LONG, C_SHORT, COL_W, FIG, INK2  # noqa: E402
from .quicklook import DEFAULT_OFFSETS_MM, SHORT_RATIO_THRESHOLD, Window  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "derived"
N_VALUES = [1, 3, 10, 30, 100, 300, 1000, 3000]
MAX_BLOCKS = 30
OFFSET_MM = sum(DEFAULT_OFFSETS_MM.values())


def fit_plane(p: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Plano por mínimos cuadrados totales. Devuelve (centroide, normal, residuos ortogonales)."""
    c = p.mean(axis=0)
    _, _, vt = np.linalg.svd(p - c, full_matrices=False)
    n = vt[-1]
    if n[2] < 0:
        n = -n
    return c, n, (p - c) @ n


def session_rows(mid: str, rep: int, window: Window) -> list[dict]:
    spec = PROTOCOL[mid]
    path = measurement_path(ROOT / "data", spec) / f"rep_{rep:02d}"
    meta = json.loads((path / "metadata.json").read_text(encoding="utf-8"))
    gt = float(meta["request"]["ground_truth_mm"])
    with h5py.File(path / "frames.h5", "r") as f:
        n = int(f["session/committed_frames"][()])
        H, W = f["frames/z"].shape[1:]
        r, c = window.slices(H, W)
        xyz = np.stack([f[f"frames/{k}"][:n, r, c].astype(np.float32) for k in ("x", "y", "z")], axis=-1)
        conf = f["frames/confidence"][:n, r, c]
        amp = np.median(f["frames/amplitude"][:60, r, c].astype(np.float32), axis=0)
        namp = np.median(f["frames/norm_amplitude"][:60, r, c].astype(np.float32), axis=0)
    xyz[(conf & 1) == 1] = np.nan
    short = (amp / np.maximum(namp, 1e-6)) < SHORT_RATIO_THRESHOLD
    regime = "short" if short.mean() > 0.5 else "long"
    mask = short if regime == "short" else ~short
    pts = xyz[:, mask, :]                                   # (frames, pixels, 3)
    rows = []
    for N in N_VALUES:
        n_blocks = n // N
        starts = np.linspace(0, (n_blocks - 1) * N, min(n_blocks, MAX_BLOCKS)).astype(int)
        starts = (starts // N) * N
        for b, s0 in enumerate(np.unique(starts)):
            avg = np.nanmean(pts[s0:s0 + N], axis=0)
            avg = avg[np.all(np.isfinite(avg), axis=1)]
            cen, nrm, res = fit_plane(avg.astype(np.float64))
            z0 = cen[2] - (nrm[0] * (0 - cen[0]) + nrm[1] * (0 - cen[1])) / nrm[2]
            rows.append({"measurement_id": mid, "repetition": rep, "distance_mm": gt, "regime": regime,
                         "N": N, "block": b, "n_pixels": int(len(avg)),
                         "rmse_mm": float(np.sqrt(np.mean(res ** 2))),
                         "bias_mm": float(z0 - gt - OFFSET_MM),
                         "tilt_deg": float(np.degrees(np.arccos(abs(nrm[2]))))})
    print(f"  {mid} rep_{rep:02d}: {regime}, {mask.sum()} px", flush=True)
    return rows


def plot(summary: pd.DataFrame) -> None:
    fig, ax = plt.subplots(1, 2, figsize=(COL_W, 1.9))
    for dist, g in summary.groupby("distance_mm"):
        color = C_SHORT if g.regime.iloc[0] == "short" else C_LONG
        ax[0].loglog(g.N, g.rmse_mean, "-o", ms=2.3, lw=0.9, color=color)
        if g.regime.iloc[0] == "long":
            k = {1800.0: 1.13, 1500.0: 0.88}.get(dist, 1.0)
            ax[0].text(g.N.iloc[-1] * 1.4, g.rmse_mean.iloc[-1] * k, f"{int(dist)}", fontsize=6, color=INK2,
                       va="center")
        elif dist == 800.0:
            ax[0].text(g.N.iloc[-1] * 1.4, g.rmse_mean.iloc[-1], "500-1200", fontsize=6, color=INK2,
                       va="center")
        ax[1].semilogx(g.N, g.bias_mean, "-o", ms=2.3, lw=0.9, color=color)
        nudge = {500.0: -0.45, 1800.0: 0.35}.get(dist, 0.0)
        ax[1].text(g.N.iloc[-1] * 1.4, g.bias_mean.iloc[-1] + nudge, f"{int(dist)}", fontsize=6, color=INK2,
                   va="center")
    n = np.array([1, 3000])
    first = summary[summary.N == 1].rmse_mean.max()
    ax[0].loglog(n, first * n ** -0.5, ls=(0, (3, 3)), color=INK2, lw=0.7)
    ax[0].set_xlabel("Averaged frames")
    ax[0].set_ylabel("Plane RMSE (mm)")
    ax[0].set_title("(a) Flatness", fontsize=7.5)
    ax[0].set_xlim(0.7, 40000)
    ax[1].set_xlim(0.7, 12000)
    ax[1].set_xlabel("Averaged frames")
    ax[1].set_ylabel("Plane bias (mm)")
    ax[1].set_title("(b) Bias", fontsize=7.5)
    handles = [plt.Line2D([], [], color=C_LONG, marker="o", ms=3, lw=0.9, label="long exposure"),
               plt.Line2D([], [], color=C_SHORT, marker="o", ms=3, lw=0.9, label="short exposure")]
    fig.legend(handles=handles, loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(0.5, -0.06))
    fig.tight_layout(rect=(0, 0.06, 1, 1), w_pad=1.0)
    fig.savefig(FIG / "fig_plane_averaging.pdf")
    plt.close(fig)


def main() -> None:
    rows = []
    for mid in ("C01", "C02", "C03", "C04", "C05"):
        for rep in range(1, PROTOCOL[mid].repetitions + 1):
            rows += session_rows(mid, rep, Window())
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "plane_averaging.csv", index=False)
    summary = (df.groupby(["measurement_id", "distance_mm", "regime", "N"])
                 .agg(rmse_mean=("rmse_mm", "mean"), rmse_sd=("rmse_mm", "std"),
                      bias_mean=("bias_mm", "mean"), bias_sd=("bias_mm", "std"),
                      tilt_deg=("tilt_deg", "mean"), n_pixels=("n_pixels", "median"),
                      n_estimates=("rmse_mm", "size"))
                 .reset_index())
    summary.to_csv(OUT / "plane_averaging_summary.csv", index=False)
    plot(summary)
    pd.set_option("display.width", 200)
    print(summary.round(3).to_string(index=False))
    for mid, g in summary.groupby("measurement_id"):
        a, b = g[g.N == 1].iloc[0], g[g.N == 3000].iloc[0]
        print(f"{mid}: RMSE {a.rmse_mean:.2f} -> {b.rmse_mean:.2f} mm ({100 * (1 - b.rmse_mean / a.rmse_mean):.1f}% menos); "
              f"sesgo {a.bias_mean:+.2f} (sd {a.bias_sd:.2f}) -> {b.bias_mean:+.2f} mm")


if __name__ == "__main__":
    main()
