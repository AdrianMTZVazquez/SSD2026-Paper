"""Resumen de la campaña a partir del cache de quicklook.

Uso (desde SSD/):  python -m analysis.campaign_summary

Salidas en ``data/derived/``:
    campaign_summary.csv        una fila por medición (temperaturas, sesgo, σ por exposición)
    sigma_model_validation.csv  σ de validación vs modelo log-lineal ajustado sólo con C
    bias_vs_temperature.csv     pendiente sesgo/temperatura por medición de validación
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .quicklook import update_stats

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "derived"


def campaign_summary(d: pd.DataFrame) -> pd.DataFrame:
    return d.groupby("measurement_id").agg(
        n=("repetition", "size"), gt_mm=("ground_truth_mm", "first"), gt_source=("gt_source", "first"),
        temp_min_c=("temp_mean_c", "min"), temp_max_c=("temp_mean_c", "max"),
        bias_corr_mm=("bias_corr_mm", "mean"), bias_sd_mm=("bias_corr_mm", "std"),
        sigma_long_mm=("sigma_long_mm", "mean"), sigma_short_mm=("sigma_short_mm", "mean"),
        pct_short=("pct_short", "mean"), invalid_pct=("invalid_pct", "mean")).reset_index()


def sigma_model_validation(d: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for col, regime in (("sigma_long_mm", "larga"), ("sigma_short_mm", "corta")):
        c = d[d.campaign == "characterization"].dropna(subset=[col])
        v = d[d.campaign == "validation"].dropna(subset=[col])
        if c.ground_truth_mm.nunique() < 2:
            continue
        k = np.polyfit(c.ground_truth_mm, np.log(c[col]), 1)
        for mid, g in v.groupby("measurement_id"):
            dist = g.ground_truth_mm.iloc[0]
            pred = float(np.exp(np.polyval(k, dist)))
            rows.append({"measurement_id": mid, "exposicion": regime, "distancia_mm": dist,
                         "sigma_obs_mm": g[col].mean(), "sigma_pred_mm": pred,
                         "error_pct": 100 * (g[col].mean() / pred - 1),
                         "puntos_C": " ".join(f"{x:g}" for x in sorted(c.ground_truth_mm.unique()))})
    return pd.DataFrame(rows)


def bias_vs_temperature(d: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for mid, x in d[d.campaign == "validation"].groupby("measurement_id"):
        k = np.polyfit(x.temp_mean_c, x.bias_corr_mm, 1)
        rows.append({"measurement_id": mid, "slope_mm_per_c": k[0],
                     "temp_range_c": x.temp_mean_c.max() - x.temp_mean_c.min(),
                     "bias_sd_mm": x.bias_corr_mm.std(),
                     "resid_sd_mm": (x.bias_corr_mm - np.polyval(k, x.temp_mean_c)).std()})
    return pd.DataFrame(rows)


def main() -> None:
    d = update_stats(ROOT, verbose=False)
    OUT.mkdir(parents=True, exist_ok=True)
    for name, df in (("campaign_summary", campaign_summary(d)),
                     ("sigma_model_validation", sigma_model_validation(d)),
                     ("bias_vs_temperature", bias_vs_temperature(d))):
        df.to_csv(OUT / f"{name}.csv", index=False)
        print(f"\n{name} -> {OUT / (name + '.csv')}\n{df.round(2).to_string(index=False)}")


if __name__ == "__main__":
    main()
