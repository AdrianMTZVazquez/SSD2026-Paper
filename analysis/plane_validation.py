"""RMSE del plano tras promediar N frames (observado) vs predicción del modelo, en validación.

Uso (desde SSD/):  python -m analysis.plane_validation

Para cada sesión V01–V04 (120 frames) y N en N_VALUES, la sesión se divide en
bloques de N frames; en cada bloque se promedian x, y, z por píxel y se ajusta un
plano (mínimos cuadrados totales) a los píxeles de cada régimen en la ROI con
al menos MIN_PIXELS píxeles. La predicción es independiente de V:

    RMSE_pred(N) = sqrt(σ_model(d)^2 / N + floor_r^2)

con σ_model de la ecuación (1) (ajustada en C01–C05) y floor_r el piso de
planitud medido en C01–C05 con 3000 frames (``plane_averaging_summary.csv``).

Escribe:
    data/derived/plane_validation.csv          observado vs predicho por medición, régimen y N
    manuscript/tables/tab_plane_validation.tex tabla LaTeX
"""

from __future__ import annotations

import json
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

from itof_acquisition.config import PROTOCOL
from itof_acquisition.noise_model import NoiseModel, classify_exposure
from itof_acquisition.planner import measurement_path

from .plane_averaging import fit_plane
from .quicklook import SHORT_RATIO_THRESHOLD, Window

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "derived" / "plane_validation.csv"
TEX = ROOT / "manuscript" / "tables" / "tab_plane_validation.tex"
N_VALUES = [1, 3, 10, 30, 60, 120]
MIN_PIXELS = 1000


def session_rows(mid: str, rep: int, window: Window, model: NoiseModel) -> list[dict]:
    path = measurement_path(ROOT / "data", PROTOCOL[mid]) / f"rep_{rep:02d}"
    meta = json.loads((path / "metadata.json").read_text(encoding="utf-8"))
    gt = float(meta["request"]["ground_truth_mm"])
    with h5py.File(path / "frames.h5", "r") as f:
        n = int(f["session/committed_frames"][()])
        H, W = f["frames/z"].shape[1:]
        r, c = window.slices(H, W)
        xyz = np.stack([f[f"frames/{k}"][:n, r, c].astype(np.float32) for k in ("x", "y", "z")], axis=-1)
        conf = f["frames/confidence"][:n, r, c]
        a_all = f["frames/amplitude"][:n, r, c].astype(np.float32)
        an_all = f["frames/norm_amplitude"][:n, r, c].astype(np.float32)
    xyz[(conf & 1) == 1] = np.nan
    amp, namp = np.median(a_all[:60], axis=0), np.median(an_all[:60], axis=0)
    short = (amp / np.maximum(namp, 1e-6)) < SHORT_RATIO_THRESHOLD           # etiqueta (mediana de 60)
    short_frame = classify_exposure(a_all, an_all)                             # régimen en cada frame
    var_long, var_short = model.sigma(gt, False) ** 2, model.sigma(gt, True) ** 2
    rows = []
    for regime, mask in (("long", ~short), ("short", short)):
        if mask.sum() < MIN_PIXELS:
            continue
        pts = xyz[:, mask, :]
        var_frame = np.where(short_frame[:, mask], var_short, var_long)      # (frames, pixels)
        floor = model.floor_short_mm if regime == "short" else model.floor_long_mm
        for N in N_VALUES:
            for b in range(n // N):
                sl = slice(b * N, (b + 1) * N)
                avg = np.nanmean(pts[sl], axis=0)
                ok = np.all(np.isfinite(avg), axis=1)
                _, _, res = fit_plane(avg[ok].astype(np.float64))
                # varianza de la media de N frames por píxel = media de las varianzas por frame / N
                var_mean = var_frame[sl][:, ok].mean(axis=0) / N
                rows.append({"measurement_id": mid, "repetition": rep, "distance_mm": gt, "regime": regime,
                             "N": N, "n_pixels": int(ok.sum()), "rmse_mm": float(np.sqrt(np.mean(res ** 2))),
                             "rmse_pred_frame_mm": float(np.sqrt(var_mean.mean() + floor ** 2)),
                             "switching_pct": float(100 * short_frame[:, mask].any(0).mean()
                                                    if regime == "long" else
                                                    100 * (~short_frame[:, mask]).any(0).mean())})
    return rows


def write_tex(df: pd.DataFrame) -> None:
    cases = df[["measurement_id", "regime", "distance_mm"]].drop_duplicates().values.tolist()
    cols = [1, 10, 120]
    lines = [r"\begin{tabular}{@{}llrrrrrr@{}}", r"\toprule",
             r" & & \multicolumn{2}{c}{1 frame} & \multicolumn{2}{c}{10 frames} & \multicolumn{2}{c}{120 frames} \\",
             r"\cmidrule(lr){3-4}\cmidrule(lr){5-6}\cmidrule(lr){7-8}",
             r"$d$ (mm) & Regime & Meas. & Model & Meas. & Model & Meas. & Model \\", r"\midrule"]
    for mid, regime, dist in cases:
        g = df[(df.measurement_id == mid) & (df.regime == regime)].set_index("N")
        cells = " & ".join(f"{g.loc[N, 'rmse_obs_mm']:.2f} & {g.loc[N, 'rmse_pred_mm']:.2f}" for N in cols)
        lines.append(f"{dist:.0f} & {regime} & {cells} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    TEX.parent.mkdir(parents=True, exist_ok=True)
    TEX.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    model = NoiseModel.from_json(ROOT / "data" / "derived" / "paper_numbers.json",
                                 ROOT / "data" / "derived" / "plane_averaging_summary.csv")
    rows = []
    for mid in ("V01", "V02", "V03", "V04"):
        for rep in range(1, PROTOCOL[mid].repetitions + 1):
            rows += session_rows(mid, rep, Window(), model)
        print(f"  {mid} listo", flush=True)
    raw = pd.DataFrame(rows)
    df = (raw.groupby(["measurement_id", "regime", "distance_mm", "N"])
             .agg(rmse_obs_mm=("rmse_mm", "mean"), rmse_obs_sd=("rmse_mm", "std"),
                  rmse_pred_mm=("rmse_pred_frame_mm", "mean"), switching_pct=("switching_pct", "mean"),
                  n_estimates=("rmse_mm", "size"), n_pixels=("n_pixels", "median"))
             .reset_index())
    sig = model.sigma(df.distance_mm.to_numpy(), (df.regime == "short").to_numpy())
    floor = np.where(df.regime == "short", model.floor_short_mm, model.floor_long_mm)
    df["sigma_model_mm"] = sig
    df["rmse_pred_fixed_label_mm"] = np.sqrt(sig ** 2 / df.N + floor ** 2)   # sin régimen por frame
    df["error_pct"] = 100 * (df.rmse_obs_mm / df.rmse_pred_mm - 1)
    df["error_fixed_label_pct"] = 100 * (df.rmse_obs_mm / df.rmse_pred_fixed_label_mm - 1)
    df.to_csv(OUT, index=False)
    write_tex(df)
    pd.set_option("display.width", 200)
    print(df.round(3).to_string(index=False))
    print("max |error| %:", round(df.error_pct.abs().max(), 1),
          "| mediana |error| %:", round(df.error_pct.abs().median(), 1))
    for (mid, reg), g in df.groupby(["measurement_id", "regime"]):
        print(f"{mid} {reg}: error % por N", dict(zip(g.N, g.error_pct.round(1))))


if __name__ == "__main__":
    main()
