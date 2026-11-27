"""Figuras y números del manuscrito (IEEE, congreso).

Uso (desde SSD/):  python -m analysis.paper_figures

Lee el caché de quicklook (lo actualiza si hay sesiones nuevas) y escribe:
    manuscript/figures/fig_sigma_model.pdf    σ vs distancia por exposición + modelo + validación
    manuscript/figures/fig_regime_maps.pdf    mapa de exposición y σ temporal (sesión mixta)
    manuscript/figures/fig_drift.pdf          sesgo vs temperatura (V03) y estados de V04
    data/derived/paper_numbers.json           todos los números citados en el texto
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
from matplotlib.colors import ListedColormap  # noqa: E402

from itof_acquisition.config import PROTOCOL  # noqa: E402
from itof_acquisition.planner import measurement_path  # noqa: E402

from .quicklook import SHORT_RATIO_THRESHOLD, between_within_table, update_stats  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "manuscript" / "figures"
NUMBERS = ROOT / "data" / "derived" / "paper_numbers.json"

C_LONG, C_SHORT, INK2, GRID = "#2a78d6", "#eb6834", "#52514e", "#e6e5e0"
REGIMES = (("sigma_long_mm", "long", C_LONG, "o"), ("sigma_short_mm", "short", C_SHORT, "s"))
COL_W = 3.45  # ancho de columna IEEE (in)

plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"],
                     "font.size": 8, "axes.labelsize": 8, "legend.fontsize": 7, "xtick.labelsize": 7,
                     "ytick.labelsize": 7, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.5,
                     "pdf.fonttype": 42, "savefig.bbox": "tight", "savefig.pad_inches": 0.02})


def fit_loglinear(x: np.ndarray, y: np.ndarray) -> dict:
    """ln σ = a + b·d  (d en m). Devuelve coeficientes, errores estándar y R²."""
    X = np.column_stack([np.ones_like(x), x])
    coef, *_ = np.linalg.lstsq(X, np.log(y), rcond=None)
    resid = np.log(y) - X @ coef
    dof = max(len(x) - 2, 1)
    cov = (resid @ resid / dof) * np.linalg.inv(X.T @ X)
    r2 = 1 - (resid @ resid) / np.sum((np.log(y) - np.log(y).mean()) ** 2)
    return {"a": coef[0], "b_per_m": coef[1], "se_a": np.sqrt(cov[0, 0]), "se_b": np.sqrt(cov[1, 1]),
            "r2_log": r2, "n_sessions": int(len(x)), "distances_mm": sorted(set((1000 * x).round().tolist()))}


def sigma_model(d: pd.DataFrame) -> tuple[dict, list[dict]]:
    models, rows = {}, []
    for col, name, *_ in REGIMES:
        c = d[d.campaign == "characterization"].dropna(subset=[col])
        m = fit_loglinear(c.ground_truth_mm.to_numpy() / 1000, c[col].to_numpy())
        models[name] = m
        for mid, g in d[d.campaign == "validation"].dropna(subset=[col]).groupby("measurement_id"):
            dist = float(g.ground_truth_mm.iloc[0])
            pred = float(np.exp(m["a"] + m["b_per_m"] * dist / 1000))
            rows.append({"measurement_id": mid, "regime": name, "distance_mm": dist, "n": int(len(g)),
                         "sigma_obs_mm": float(g[col].mean()), "sigma_obs_sd_mm": float(g[col].std()),
                         "sigma_pred_mm": pred, "error_pct": 100 * (float(g[col].mean()) / pred - 1),
                         "pct_short": float(g.pct_short.mean())})
    return models, rows


def fig_sigma_model(d: pd.DataFrame, models: dict) -> None:
    fig, ax = plt.subplots(figsize=(COL_W, 2.4))
    xs = np.linspace(450, 1850, 200)
    for col, name, color, marker in REGIMES:
        m = models[name]
        c = d[d.campaign == "characterization"].dropna(subset=[col])
        v = d[d.campaign == "validation"].dropna(subset=[col]).groupby("measurement_id").agg(
            x=("ground_truth_mm", "first"), y=(col, "mean"), s=(col, "std"))
        ax.plot(xs, np.exp(m["a"] + m["b_per_m"] * xs / 1000), color=color, lw=1.2)
        ax.scatter(c.ground_truth_mm, c[col], s=14, marker=marker, color=color, edgecolor="white",
                   linewidth=0.4, zorder=3, label=f"{name} exp., characterization")
        ax.errorbar(v.x, v.y, yerr=v.s, fmt=marker, ms=4.5, mfc="white", mec=color, mew=1.0,
                    ecolor=color, elinewidth=0.8, capsize=2, zorder=4, label=f"{name} exp., validation")
    ax.set_yscale("log")
    ax.set_yticks([4, 6, 10, 20, 40, 70])
    ax.get_yaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set_xlabel("Target distance (mm)")
    ax.set_ylabel(r"Temporal noise $\sigma_z$ (mm)")
    ax.legend(loc="center right", frameon=False, handletextpad=0.3)
    fig.savefig(FIG / "fig_sigma_model.pdf")
    plt.close(fig)


def fig_regime_maps(session: Path, frames: int = 600) -> dict:
    with h5py.File(session / "frames.h5", "r") as f:
        n = int(f["session/committed_frames"][()])
        z = f["frames/z"][:min(n, frames)].astype(np.float32)
        conf = f["frames/confidence"][:min(n, frames)]
        amp = np.median(f["frames/amplitude"][:60].astype(np.float32), axis=0)
        namp = np.median(f["frames/norm_amplitude"][:60].astype(np.float32), axis=0)
    z[(conf & 1) == 1] = np.nan
    sd = np.nanstd(z, axis=0, ddof=1)
    short = (amp / np.maximum(namp, 1e-6)) < SHORT_RATIO_THRESHOLD
    fig, ax = plt.subplots(1, 2, figsize=(COL_W, 1.45))
    ax[0].imshow(short, cmap=ListedColormap([C_LONG, C_SHORT]), interpolation="nearest")
    ax[0].set_title("(a) Exposure regime", fontsize=7.5)
    im = ax[1].imshow(sd, cmap="magma", vmin=0, vmax=np.nanpercentile(sd, 98))
    ax[1].set_title("(b) Temporal noise (mm)", fontsize=7.5)
    cb = fig.colorbar(im, ax=ax[1], fraction=0.035, pad=0.02)
    cb.ax.tick_params(labelsize=6)
    for a in ax:
        a.set_xticks([]), a.set_yticks([]), a.grid(False)
        for s in a.spines.values():
            s.set_visible(False)
    ax[0].legend(handles=[plt.Rectangle((0, 0), 1, 1, color=C_LONG), plt.Rectangle((0, 0), 1, 1, color=C_SHORT)],
                 labels=["long", "short"], fontsize=6, loc="upper right", frameon=True, handlelength=0.8)
    fig.savefig(FIG / "fig_regime_maps.pdf")
    plt.close(fig)
    return {"session": session.relative_to(ROOT).as_posix(), "pct_short_full_frame": float(100 * short.mean()),
            "sigma_median_long": float(np.nanmedian(sd[~short])), "sigma_median_short": float(np.nanmedian(sd[short]))}


def fig_drift(d: pd.DataFrame) -> dict:
    v03 = d[d.measurement_id == "V03"].sort_values("repetition")
    v04 = d[d.measurement_id == "V04"].sort_values("repetition")
    k = np.polyfit(v03.temp_mean_c, v03.bias_raw_mm, 1)
    resid = v03.bias_raw_mm - np.polyval(k, v03.temp_mean_c)
    fig, ax = plt.subplots(1, 2, figsize=(COL_W, 1.7))
    ax[0].scatter(v03.temp_mean_c, v03.bias_raw_mm, s=8, color=C_LONG, edgecolor="white", linewidth=0.3)
    t = np.linspace(v03.temp_mean_c.min(), v03.temp_mean_c.max(), 10)
    ax[0].plot(t, np.polyval(k, t), color=INK2, lw=0.9)
    ax[0].set_xlabel("Illumination temp. (°C)")
    ax[0].set_ylabel("Session mean error (mm)")
    ax[0].set_title("(a) V03, 1350 mm", fontsize=7.5)
    ax[1].plot(v04.repetition, v04.sigma_long_mm, "-o", ms=2.5, lw=0.7, color=C_LONG)
    ax[1].set_xlabel("Repetition")
    ax[1].set_ylabel(r"$\sigma_z$ (mm)")
    ax[1].set_title("(b) V04, 1700 mm", fontsize=7.5)
    fig.tight_layout(w_pad=1.0)
    fig.savefig(FIG / "fig_drift.pdf")
    plt.close(fig)
    hi, lo = v04[v04.sigma_long_mm > 6.8], v04[v04.sigma_long_mm < 5.8]
    return {"v03_slope_mm_per_c": float(k[0]), "v03_temp_range_c": [float(v03.temp_mean_c.min()), float(v03.temp_mean_c.max())],
            "v03_bias_sd_mm": float(v03.bias_raw_mm.std()), "v03_resid_sd_mm": float(resid.std()),
            "v04_state_high": {"n": int(len(hi)), "sigma_mm": float(hi.sigma_long_mm.mean()), "bias_raw_mm": float(hi.bias_raw_mm.mean())},
            "v04_state_low": {"n": int(len(lo)), "sigma_mm": float(lo.sigma_long_mm.mean()), "bias_raw_mm": float(lo.bias_raw_mm.mean())},
            "v04_intermediate_n": int(len(v04) - len(hi) - len(lo))}


def main() -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    d = update_stats(ROOT, verbose=False)
    models, validation = sigma_model(d)
    fig_sigma_model(d, models)
    v03_rep = measurement_path(ROOT / "data", PROTOCOL["V03"]) / "rep_45"
    maps = fig_regime_maps(v03_rep)
    drift = fig_drift(d)
    bw = between_within_table(d).reset_index().to_dict(orient="records")
    temps = d.groupby("campaign").temp_mean_c.agg(["min", "max"]).round(2).to_dict(orient="index")
    numbers = {"n_sessions": int(len(d)), "sessions_by_campaign": d.campaign.value_counts().to_dict(),
               "frames_by_campaign": d.groupby("campaign").frames_used.median().to_dict(),
               "invalid_pct_max": float(d.invalid_pct.max()), "temperature_range_c": temps,
               "sigma_model": models, "sigma_validation": validation, "regime_maps": maps,
               "between_within": bw, "drift": drift}
    NUMBERS.write_text(json.dumps(numbers, indent=2, default=float), encoding="utf-8")
    print(json.dumps(numbers, indent=1, default=lambda x: round(float(x), 4)))


if __name__ == "__main__":
    main()
