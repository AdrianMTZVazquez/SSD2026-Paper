"""Análisis de la toma térmica T01 (arranque en frío, 3600 s a 1200 mm).

Uso (desde SSD/):  python -m analysis.thermal_t01 [T01|T02]   (T01 por omisión)

La sesión se procesa en bloques de BLOCK_S segundos (lectura por trozos; el
archivo pesa ~15 GB). En cada bloque, dentro de la ROI:

* régimen de cada píxel por la mediana del cociente amplitude/norm_amplitude del bloque;
* profundidad media por régimen (mediana sobre píxeles de la media temporal);
* ruido por régimen (mediana sobre píxeles de la desviación temporal);
* fracción de píxeles en exposición corta y temperatura media de iluminación.

Además: ajuste exponencial T(t) = T_inf - ΔT·exp(-t/τ), pendiente profundidad vs
temperatura, tiempo hasta estabilizar y desviación de Allan de la profundidad
media (régimen largo) con promediado hasta ~20 min.

Escribe:
    data/derived/t01_blocks.csv
    data/derived/t01_summary.json
    manuscript/figures/fig_t01.pdf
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
import pandas as pd  # noqa: E402
from scipy.optimize import curve_fit  # noqa: E402

from itof_acquisition.config import PROTOCOL  # noqa: E402
from itof_acquisition.noise_model import DEFAULT_MODEL, SHORT_RATIO_THRESHOLD  # noqa: E402
from itof_acquisition.planner import measurement_path  # noqa: E402

from .paper_extra import overlapping_adev  # noqa: E402
from .paper_figures import C_LONG, C_SHORT, COL_W, FIG, INK2  # noqa: E402
from .quicklook import Window  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "derived"
MID = sys.argv[1] if len(sys.argv) > 1 else "T01"
SESSION = measurement_path(ROOT / "data", PROTOCOL[MID]) / "rep_01"
TAG = MID.lower()
BLOCK_S = 60.0
INK = "#333333"


def exp_rise(t, t_inf, dT, tau):
    return t_inf - dT * np.exp(-t / tau)


def main() -> None:
    meta = json.loads((SESSION / "metadata.json").read_text(encoding="utf-8"))
    rows, series_long, series_short, t_series = [], [], [], []
    with h5py.File(SESSION / "frames.h5", "r") as f:
        n = int(f["session/committed_frames"][()])
        H, W = f["frames/z"].shape[1:]
        r, c = Window().slices(H, W)
        t_ns = f["frames/host_monotonic_ns"][:n].astype(np.float64)
        temp = f["frames/illumination_temp_c"][:n].astype(np.float64)
        t = (t_ns - t_ns[0]) * 1e-9
        fps = (n - 1) / t[-1]
        bs = int(round(BLOCK_S * fps))
        for b0 in range(0, n - bs + 1, bs):
            sl = slice(b0, b0 + bs)
            z = f["frames/z"][sl, r, c].astype(np.float32)
            a = f["frames/amplitude"][sl, r, c].astype(np.float32)
            an = f["frames/norm_amplitude"][sl, r, c].astype(np.float32)
            conf = f["frames/confidence"][sl, r, c]
            z[((conf & 1) == 1) | (z <= 0)] = np.nan
            short = np.median(a, 0) < SHORT_RATIO_THRESHOLD * np.maximum(np.median(an, 0), 1e-6)
            row = {"t_min": float(t[b0:b0 + bs].mean() / 60), "temp_c": float(temp[sl].mean()),
                   "pct_short": float(100 * short.mean())}
            for reg, m in (("long", ~short), ("short", short)):
                if m.sum() < 200:
                    continue
                zm = z[:, m]
                row[f"depth_{reg}_mm"] = float(np.nanmedian(np.nanmean(zm, 0)))
                row[f"sigma_{reg}_mm"] = float(np.nanmedian(np.nanstd(zm, 0, ddof=1)))
                (series_long if reg == "long" else series_short).append(np.nanmean(zm, 1))
            t_series.append(t[sl])
            rows.append(row)
            print(f"  {row['t_min']:5.1f} min  {row['temp_c']:5.2f} °C  short {row['pct_short']:5.1f}%", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / f"{TAG}_blocks.csv", index=False)

    # temperatura: ajuste exponencial sobre todos los frames
    p, _ = curve_fit(exp_rise, t, temp, p0=(temp[-1] + 1, temp[-1] - temp[0], 900), maxfev=20000)
    t_inf, dT, tau = (float(v) for v in p)
    # profundidad vs temperatura y estabilización (régimen dominante en la ROI)
    summary = {"session": str(SESSION.relative_to(ROOT).as_posix()), "final_status": meta.get("final_status"),
               "frames": int(n), "fps": float(fps), "duration_min": float(t[-1] / 60),
               "temp_start_c": float(temp[:int(fps * 10)].mean()), "temp_end_c": float(temp[-int(fps * 10):].mean()),
               "temp_fit": {"t_inf_c": t_inf, "delta_c": dT, "tau_min": tau / 60},
               "pct_short_first": float(df.pct_short.iloc[0]), "pct_short_last": float(df.pct_short.iloc[-1])}
    for reg in ("long", "short"):
        col = f"depth_{reg}_mm"
        if col not in df or df[col].isna().all():
            continue
        g = df.dropna(subset=[col])
        k = np.polyfit(g.temp_c, g[col], 1)
        dev = g[col] - g[col].iloc[-5:].mean()
        stable = g.t_min[(dev.abs() > 0.1)[::-1].cumsum()[::-1] == 0]
        sig = f"sigma_{reg}_mm"
        ks = np.polyfit(g.temp_c, 100 * (g[sig] / g[sig].mean() - 1), 1)[0]
        summary[reg] = {"depth_change_mm": float(g[col].iloc[-1] - g[col].iloc[0]),
                        "slope_mm_per_c": float(k[0]),
                        "r": float(np.corrcoef(g.temp_c, g[col])[0, 1]),
                        "resid_sd_mm": float(np.std(g[col] - np.polyval(k, g.temp_c))),
                        "stable_within_0p1mm_after_min": float(stable.iloc[0]) if len(stable) else None,
                        "sigma_first_mm": float(g[sig].iloc[0]), "sigma_last_mm": float(g[sig].iloc[-1]),
                        "sigma_change_pct_per_c": float(ks),
                        "sigma_model_mm": float(DEFAULT_MODEL.sigma(PROTOCOL[MID].nominal_distance_mm, reg == "short"))}
    # Allan del régimen largo (serie continua, concatenando bloques)
    if series_long:
        x = np.concatenate(series_long)
        taus = np.unique(np.round(np.logspace(0, np.log10(len(x) / 2.5), 30)).astype(int))
        adev = overlapping_adev(x, taus)
        i = int(np.nanargmin(adev))
        summary["allan_long"] = {"tau_min_s": float(taus[i] / fps), "adev_min_mm": float(adev[i]),
                                 "adev_1frame_mm": float(adev[0]),
                                 "adev_at_600s_mm": float(np.interp(600, taus / fps, adev))}
    (OUT / f"{TAG}_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # figura
    fig, ax = plt.subplots(3, 1, figsize=(COL_W, 3.9), sharex=True)
    tm = t / 60
    ax[0].plot(tm[::20], temp[::20], color=INK, lw=0.9)
    ax[0].plot(tm[::200], exp_rise(t[::200], *p), color=INK2, lw=0.8, ls=(0, (3, 2)))
    ax[0].set_ylabel("Illumination\ntemp. (°C)")
    ax[0].set_title(f"(a) Temperature, time constant {tau / 60:.1f} min", fontsize=7.5)
    for reg, color in (("long", C_LONG), ("short", C_SHORT)):
        col = f"depth_{reg}_mm"
        if col in df and df[col].notna().any():
            ax[1].plot(df.t_min, df[col] - df[col].iloc[-5:].mean(), "-o", ms=2, lw=0.8, color=color, label=reg)
            ax[2].plot(df.t_min, 100 * (df[f"sigma_{reg}_mm"] / df[f"sigma_{reg}_mm"].iloc[-5:].mean() - 1),
                       "-o", ms=2, lw=0.8, color=color, label=reg)
    ax[1].axhline(0, color=INK2, lw=0.5)
    ax[1].set_ylabel("Depth change\n(mm)")
    ax[1].set_title("(b) Mean depth relative to the last 5 min", fontsize=7.5)
    ax[1].legend(frameon=False, fontsize=6, loc="lower right", title="exposure", title_fontsize=6)
    ax[2].axhline(0, color=INK2, lw=0.5)
    ax[2].set_ylabel("Noise change\n(%)")
    ax[2].set_title("(c) Temporal noise relative to the last 5 min", fontsize=7.5)
    ax[2].set_xlabel("Time since start (min)")
    fig.tight_layout(h_pad=0.5)
    fig.savefig(FIG / f"fig_{TAG}.pdf")
    plt.close(fig)
    print(json.dumps(summary, indent=1, default=lambda v: round(float(v), 4)))


if __name__ == "__main__":
    main()
