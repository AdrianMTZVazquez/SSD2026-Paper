"""Figuras y números adicionales del manuscrito: temperatura, Allan, autocorrelación, estados de V04.

Uso (desde SSD/):  python -m analysis.paper_extra

Escribe:
    manuscript/figures/fig_validation_timeline.pdf   temperatura, desviación del error medio y σ por repetición (V01–V04)
    manuscript/figures/fig_error_vs_temperature.pdf   desviación del error medio vs temperatura (2x2)
    manuscript/figures/fig_allan.pdf                   desviación de Allan de la profundidad media (C01–C05)
    manuscript/figures/fig_v04_states.pdf              cociente de ruido y diferencia de profundidad entre estados de V04
    data/derived/paper_numbers_extra.json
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

from .compare_states import group_maps  # noqa: E402
from .paper_figures import C_LONG, C_SHORT, COL_W, FIG, GRID, INK2  # noqa: E402  (también fija rcParams)
from .quicklook import SHORT_RATIO_THRESHOLD, Window, update_stats  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
NUMBERS = ROOT / "data" / "derived" / "paper_numbers_extra.json"
FULL_W = 7.16  # ancho de página IEEE (in)
INK = "#333333"
V_IDS = ["V01", "V02", "V03", "V04"]
V04_A = [1, 17, 18, 19, 47, 48, 49, 50]
V04_B = [8, 9, 10, 12, 13, 14, 15, 16]


def regimes_of(d: pd.DataFrame, mid: str) -> list[tuple[str, str, str]]:
    g = d[d.measurement_id == mid]
    out = []
    if g.sigma_long_mm.notna().any():
        out.append(("sigma_long_mm", "long", C_LONG))
    if g.sigma_short_mm.notna().any():
        out.append(("sigma_short_mm", "short", C_SHORT))
    return out


# ----------------------------------------------------------------------------- validación vs tiempo

def fig_validation_timeline(d: pd.DataFrame) -> dict:
    fig, ax = plt.subplots(3, 4, figsize=(FULL_W, 4.3), sharex=True)
    stats = {}
    for j, mid in enumerate(V_IDS):
        g = d[d.measurement_id == mid].sort_values("repetition")
        dist = int(g.ground_truth_mm.iloc[0])
        dev = g.bias_raw_mm - g.bias_raw_mm.mean()
        ax[0, j].plot(g.repetition, g.temp_mean_c, "-", color=INK, lw=1.0)
        ax[0, j].set_title(f"{mid}, {dist} mm", fontsize=8)
        ax[1, j].plot(g.repetition, dev, "o", ms=2.2, color=INK)
        for col, name, color in regimes_of(d, mid):
            rel = 100 * (g[col] / g[col].mean() - 1)
            ax[2, j].plot(g.repetition, rel, "-o", ms=1.8, lw=0.7, color=color, label=name)
        ax[2, j].set_xlabel("Repetition")
        stats[mid] = {"temp_start_c": float(g.temp_mean_c.iloc[0]), "temp_end_c": float(g.temp_mean_c.iloc[-1]),
                      "temp_min_c": float(g.temp_mean_c.min()), "temp_max_c": float(g.temp_mean_c.max()),
                      "dev_range_mm": float(dev.max() - dev.min()),
                      "duration_min": float((pd.to_datetime(g.start_utc).iloc[-1]
                                             - pd.to_datetime(g.start_utc).iloc[0]).total_seconds() / 60)}
    ax[0, 0].set_ylabel("Illumination\ntemp. (°C)")
    ax[1, 0].set_ylabel("Mean depth\ndeviation (mm)")
    ax[2, 0].set_ylabel("Noise\nchange (%)")
    handles = [plt.Line2D([], [], color=C_LONG, marker="o", ms=3, lw=0.7, label="long exposure"),
               plt.Line2D([], [], color=C_SHORT, marker="o", ms=3, lw=0.7, label="short exposure")]
    fig.legend(handles=handles, loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=(0, 0.04, 1, 1), h_pad=0.4, w_pad=0.6)
    fig.savefig(FIG / "fig_validation_timeline.pdf")
    plt.close(fig)
    return stats


def fig_error_vs_temperature(d: pd.DataFrame) -> dict:
    fig, ax = plt.subplots(2, 2, figsize=(COL_W, 2.9), sharey=True)
    out = {}
    for k, mid in enumerate(V_IDS):
        a = ax.flat[k]
        g = d[d.measurement_id == mid]
        dev = g.bias_raw_mm - g.bias_raw_mm.mean()
        slope, icpt = np.polyfit(g.temp_mean_c, dev, 1)
        resid = dev - (slope * g.temp_mean_c + icpt)
        r = float(np.corrcoef(g.temp_mean_c, dev)[0, 1])
        a.plot(g.temp_mean_c, dev, "o", ms=2.4, color=INK, alpha=0.8)
        t = np.linspace(g.temp_mean_c.min(), g.temp_mean_c.max(), 10)
        a.plot(t, slope * t + icpt, color=INK2, lw=0.9)
        a.set_title(f"{mid}: {slope:.2f} mm/°C, r = {r:.2f}", fontsize=7.5)
        if k >= 2:
            a.set_xlabel("Illumination temp. (°C)")
        if k % 2 == 0:
            a.set_ylabel("Deviation (mm)")
        sig = {}
        for col, name, _ in regimes_of(d, mid):
            s = np.polyfit(g.temp_mean_c, 100 * (g[col] / g[col].mean() - 1), 1)[0]
            sig[name] = float(s)
        out[mid] = {"slope_mm_per_c": float(slope), "r": r, "temp_range_c": float(np.ptp(g.temp_mean_c)),
                    "dev_sd_mm": float(dev.std()), "resid_sd_mm": float(resid.std()),
                    "sigma_change_pct_per_c": sig}
    fig.tight_layout(h_pad=0.6, w_pad=0.6)
    fig.savefig(FIG / "fig_error_vs_temperature.pdf")
    plt.close(fig)
    return out


# ----------------------------------------------------------------------------- Allan y autocorrelación

def overlapping_adev(x: np.ndarray, taus: np.ndarray) -> np.ndarray:
    """Desviación de Allan solapada de una serie de promedios por frame (Allan, 1966)."""
    c = np.concatenate([[0.0], np.cumsum(x)])
    out = []
    for m in taus:
        if 2 * m >= len(x):
            out.append(np.nan)
            continue
        avg = (c[m:] - c[:-m]) / m
        diff = avg[m:] - avg[:-m]
        out.append(np.sqrt(0.5 * np.mean(diff ** 2)))
    return np.array(out)


def characterization_series(window: Window = Window()) -> list[dict]:
    rows = []
    for mid in ("C01", "C02", "C03", "C04", "C05"):
        spec = PROTOCOL[mid]
        for rep in range(1, spec.repetitions + 1):
            path = measurement_path(ROOT / "data", spec) / f"rep_{rep:02d}"
            with h5py.File(path / "frames.h5", "r") as f:
                n = int(f["session/committed_frames"][()])
                H, W = f["frames/z"].shape[1:]
                r, c = window.slices(H, W)
                z = f["frames/z"][:n, r, c].astype(np.float32)
                conf = f["frames/confidence"][:n, r, c]
                amp = np.median(f["frames/amplitude"][:60, r, c].astype(np.float32), axis=0)
                namp = np.median(f["frames/norm_amplitude"][:60, r, c].astype(np.float32), axis=0)
                t_ns = f["frames/host_monotonic_ns"][:n].astype(np.float64)
            z[(conf & 1) == 1] = np.nan
            short = (amp / np.maximum(namp, 1e-6)) < SHORT_RATIO_THRESHOLD
            regime = "short" if short.mean() > 0.5 else "long"
            mask = short if regime == "short" else ~short
            zs = z[:, mask]                                    # (N, pixels)
            zc = zs - np.nanmean(zs, axis=0)
            num = np.nansum(zc[1:] * zc[:-1], axis=0)
            den = np.nansum(zc * zc, axis=0)
            lag1 = num / np.maximum(den, 1e-9)
            series = np.nanmean(zs, axis=1)
            fps = (n - 1) / ((t_ns[-1] - t_ns[0]) * 1e-9)
            rows.append({"measurement_id": mid, "repetition": rep, "distance_mm": spec.nominal_distance_mm,
                         "regime": regime, "n_frames": n, "fps": fps, "series": series,
                         "lag1_median": float(np.nanmedian(lag1)),
                         "lag1_p05": float(np.nanpercentile(lag1, 5)), "lag1_p95": float(np.nanpercentile(lag1, 95)),
                         "series_lag1": float(np.corrcoef(series[1:], series[:-1])[0, 1])})
            print(f"  {mid} rep_{rep:02d}: {regime}, lag1 {rows[-1]['lag1_median']:+.3f}", flush=True)
    return rows


def fig_allan(rows: list[dict]) -> dict:
    taus = np.unique(np.round(np.logspace(0, np.log10(1400), 22)).astype(int))
    fig, ax = plt.subplots(figsize=(COL_W, 2.4))
    out = {}
    for mid in ("C01", "C02", "C03", "C04", "C05"):
        rr = [r for r in rows if r["measurement_id"] == mid]
        fps = np.mean([r["fps"] for r in rr])
        adev = np.nanmean([overlapping_adev(r["series"], taus) for r in rr], axis=0)
        tau_s = taus / fps
        color = C_SHORT if rr[0]["regime"] == "short" else C_LONG
        ax.loglog(tau_s, adev, "-o", ms=2.2, lw=0.9, color=color)
        ok = np.isfinite(adev)
        ax.text(tau_s[ok][-1] * 1.08, adev[ok][-1], f"{int(rr[0]['distance_mm'])} mm", fontsize=6.5,
                color=INK2, va="center")
        i_min = int(np.nanargmin(adev))
        white = adev[0] / np.sqrt(taus)
        out[mid] = {"regime": rr[0]["regime"], "fps": float(fps), "adev_1frame_mm": float(adev[0]),
                    "adev_min_mm": float(adev[i_min]), "tau_min_s": float(tau_s[i_min]),
                    "tau_min_frames": int(taus[i_min]),
                    "ratio_to_white_at_100s": float(np.interp(100, tau_s, adev / white))}
    t = np.array([0.15, 200])
    ref = 0.05 * (t / 0.15) ** -0.5
    ax.loglog(t, ref, ls=(0, (3, 3)), color=INK2, lw=0.7)
    ax.text(0.17, 0.05 * 1.25, r"$\tau^{-1/2}$", fontsize=7, color=INK2)
    ax.set_xlabel("Averaging time (s)")
    ax.set_ylabel("Allan deviation (mm)")
    ax.set_xlim(0.1, 600)
    handles = [plt.Line2D([], [], color=C_LONG, marker="o", ms=3, lw=0.9, label="long exposure"),
               plt.Line2D([], [], color=C_SHORT, marker="o", ms=3, lw=0.9, label="short exposure")]
    ax.legend(handles=handles, loc="lower left", frameon=False)
    fig.savefig(FIG / "fig_allan.pdf")
    plt.close(fig)
    return out


# ----------------------------------------------------------------------------- estados de V04

def fig_v04_states() -> dict:
    a, b = group_maps("V04", V04_A), group_maps("V04", V04_B)
    ratio = b["z_sigma"] / a["z_sigma"]
    dz = b["z_mean"] - a["z_mean"]
    fig, ax = plt.subplots(1, 2, figsize=(COL_W, 1.45))
    im0 = ax[0].imshow(ratio, cmap="RdBu_r", vmin=0.5, vmax=1.5)
    ax[0].set_title("(a) Noise ratio, state B / A", fontsize=7.5)
    im1 = ax[1].imshow(dz, cmap="RdBu_r", vmin=-6, vmax=6)
    ax[1].set_title("(b) Depth difference (mm)", fontsize=7.5)
    for a_, im in zip(ax, (im0, im1)):
        a_.set_xticks([]), a_.set_yticks([]), a_.grid(False)
        for s in a_.spines.values():
            s.set_visible(False)
        cb = fig.colorbar(im, ax=a_, fraction=0.035, pad=0.02)
        cb.ax.tick_params(labelsize=6)
    fig.savefig(FIG / "fig_v04_states.pdf")
    plt.close(fig)
    H = ratio.shape[0]
    return {"reps_A": V04_A, "reps_B": V04_B,
            "noise_ratio_median": float(np.nanmedian(ratio)),
            "noise_ratio_upper_half": float(np.nanmedian(ratio[: H // 2])),
            "noise_ratio_lower_half": float(np.nanmedian(ratio[H // 2:])),
            "amp_ratio_median": float(np.nanmedian(b["amp_mean"] / a["amp_mean"])),
            "dz_left_mm": float(np.nanmedian(dz[:, :60])), "dz_right_mm": float(np.nanmedian(dz[:, -60:]))}


def main() -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    d = update_stats(ROOT, verbose=False)
    numbers = {"validation_timeline": fig_validation_timeline(d),
               "error_vs_temperature": fig_error_vs_temperature(d)}
    c = d[d.campaign == "characterization"]
    numbers["characterization_temperature"] = {
        mid: {"temp_start_c": float(g.temp_start_c.mean()), "temp_end_c": float(g.temp_end_c.mean()),
              "within_session_change_c": float((g.temp_end_c - g.temp_start_c).mean())}
        for mid, g in c.groupby("measurement_id")}
    rows = characterization_series()
    numbers["autocorrelation"] = [{k: v for k, v in r.items() if k != "series"} for r in rows]
    numbers["allan"] = fig_allan(rows)
    numbers["v04_states"] = fig_v04_states()
    NUMBERS.write_text(json.dumps(numbers, indent=2, default=float), encoding="utf-8")
    print(json.dumps({k: v for k, v in numbers.items() if k != "autocorrelation"}, indent=1,
                     default=lambda x: round(float(x), 4)))
    lag = pd.DataFrame(numbers["autocorrelation"])
    print(lag[["measurement_id", "repetition", "regime", "fps", "lag1_median", "lag1_p05", "lag1_p95",
               "series_lag1"]].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
