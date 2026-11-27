"""Fuente única de métricas: junta los resultados derivados en data/derived/metrics.json.

Uso (desde SSD/):  python -m analysis.metrics

No recalcula nada: lee las salidas de los demás scripts (ver ``SOURCES``) y las
organiza por grupo. Cada grupo lleva ``_source`` (archivo y script que lo
produce) y el archivo completo lleva la fecha de modificación de cada fuente,
para detectar números viejos. Si una fuente falta, su grupo queda en
``missing`` en lugar de fallar.

Para regenerar todo desde los datos crudos, correr antes los scripts listados en
manuscript/PENDIENTES.md y luego este.
"""

from __future__ import annotations

import datetime as dt
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
D = ROOT / "data" / "derived"
OUT = D / "metrics.json"

SOURCES = {
    "paper_numbers.json": "analysis.paper_figures",
    "paper_numbers_extra.json": "analysis.paper_extra",
    "error_histogram.json": "analysis.error_histogram",
    "nll_comparison.json": "analysis.nll_comparison",
    "nll_amplitude.json": "analysis.nll_amplitude",
    "table_test.json": "analysis.table_test",
    "plane_averaging_summary.csv": "analysis.plane_averaging",
    "plane_validation.csv": "analysis.plane_validation",
    "runtime_check.json": "analysis.runtime_check",
    "t01_summary.json": "analysis.thermal_t01",
    "t01_spatial.json": "analysis.t01_spatial",
    "campaign_summary.csv": "analysis.campaign_summary",
    "bias_vs_temperature.csv": "analysis.campaign_summary",
}

DATASHEET = {"temp_drift_mm_per_k": 0.2, "accuracy_mm": 4.0,
             "_source": "ifm O3D303 datasheet (precisión típica ±4 mm, 18–90 % reflectividad)"}


def load(name: str):
    p = D / name
    if not p.exists():
        raise FileNotFoundError(name)
    return pd.read_csv(p) if p.suffix == ".csv" else json.loads(p.read_text(encoding="utf-8"))


def src(*names: str) -> str:
    return "; ".join(f"{n} ({SOURCES[n]})" for n in names)


def r(x, nd=4):
    return None if x is None else round(float(x), nd)


def g_dataset():
    pn = load("paper_numbers.json")
    t01 = load("t01_summary.json")
    return {"_source": src("paper_numbers.json", "t01_summary.json"),
            "sessions": {**pn["sessions_by_campaign"], "thermal": 1},
            "frames_per_session": {**pn["frames_by_campaign"], "thermal": t01["frames"]},
            "temperature_range_c": pn["temperature_range_c"],
            "invalid_pct_max": r(pn["invalid_pct_max"], 5)}


def g_noise_model():
    pn = load("paper_numbers.json")
    amp = load("nll_amplitude.json")["fit_on_characterization"]
    val = [{"case": f"{v['measurement_id']}_{v['regime']}", "distance_mm": v["distance_mm"],
            "sigma_obs_mm": r(v["sigma_obs_mm"], 3), "sigma_pred_mm": r(v["sigma_pred_mm"], 3),
            "error_pct": r(v["error_pct"], 2)} for v in pn["sigma_validation"]]
    return {"_source": src("paper_numbers.json", "nll_amplitude.json"),
            "distance_by_regime": {reg: {k: (r(v) if isinstance(v, float) else v) for k, v in pn["sigma_model"][reg].items()}
                                   for reg in ("long", "short")},
            "amplitude": {"ln_sigma": "a + b·ln(A_raw) + log_scale",
                          "a": r(amp["amp"]["coef"][0]), "b": r(amp["amp"]["coef"][1]),
                          "log_scale": r(amp["amp"]["log_scale"]),
                          "position_term_c": r(amp["amp_pos"]["coef"][2]),
                          "normalized_amplitude_b": r(amp["namp"]["coef"][1])},
            "sigma_validation": val,
            "sigma_validation_max_abs_error_pct": r(max(abs(v["error_pct"]) for v in val), 2)}


def g_calibration():
    nll = load("nll_comparison.json")["validation"]
    amp = load("nll_amplitude.json")["validation"]
    hist = load("error_histogram.json")
    tab = load("table_test.json")["results"]
    models = {k: {"nll_bits": r(v["nll_bits"]), "normalized_sd": r(v["normalized_sd"]),
                  "gain_of_ours_bits": r(v["gain_of_ours_bits"])} for k, v in nll.items()}
    models.update({f"amplitude_{k}": {"nll_bits": r(v["nll_bits"]), "normalized_sd": r(v["normalized_sd"]),
                                      "gain_of_ours_bits": r(v["gain_of_ours_bits"])}
                   for k, v in amp.items() if k not in ("ours", "oracle")})
    na = hist["normalized"]["all"]
    return {"_source": src("nll_comparison.json", "nll_amplitude.json", "error_histogram.json", "table_test.json"),
            "n_samples": nll["ours"]["n"],
            "nll_wall_validation": models,
            "normalized_error": {"sd": r(na["sd"]), "mean": r(na["mean"]), "excess_kurtosis": r(na["excess_kurtosis"]),
                                 "coverage_pct": {f"{k}sigma": r(100 * na[f"within_{k}"], 2) for k in (1, 2, 3)},
                                 "coverage_gaussian_pct": {f"{k}sigma": 100 * hist["gaussian_reference"][f"within_{k}"]
                                                           for k in (1, 2, 3)},
                                 "raw_excess_kurtosis": r(hist["raw"]["all"]["excess_kurtosis"], 2)},
            "dark_table_out_of_sample": {mid: {m: {"nll_bits": r(v["table"][m]["nll_bits"], 3),
                                                   "normalized_sd": r(v["table"][m]["normalized_sd"], 3)}
                                               for m in ("amp", "namp", "ours", "oracle")}
                                         | {"median_amplitude": r(v["table"]["median_amplitude"], 0)}
                                         for mid, v in tab.items()}}


def g_averaging():
    pa = load("plane_averaging_summary.csv")
    pv = load("plane_validation.csv")
    nmax = pa.N.max()
    rows = []
    for mid, g in pa.groupby("measurement_id"):
        a, b = g[g.N == 1].iloc[0], g[g.N == nmax].iloc[0]
        rows.append({"case": mid, "distance_mm": a.distance_mm, "regime": a.regime,
                     "rmse_1_mm": r(a.rmse_mean, 3), f"rmse_{nmax}_mm": r(b.rmse_mean, 3),
                     "reduction_pct": r(100 * (1 - b.rmse_mean / a.rmse_mean), 1),
                     "bias_change_mm": r(b.bias_mean - a.bias_mean, 3)})
    floors = pa[pa.N == nmax].groupby("regime").rmse_mean.mean()
    val = [{"case": f"{x.measurement_id}_{x.regime}", "N": int(x.N), "rmse_obs_mm": r(x.rmse_obs_mm, 3),
            "rmse_pred_mm": r(x.rmse_pred_mm, 3), "error_pct": r(x.error_pct, 2)} for x in pv.itertuples()]
    return {"_source": src("plane_averaging_summary.csv", "plane_validation.csv"),
            "characterization": rows,
            "flatness_floor_mm": {k: r(v, 3) for k, v in floors.items()},
            "validation_pred_vs_obs": val,
            "validation_max_abs_error_pct": {f"N<={n}": r(pv[pv.N <= n].error_pct.abs().max(), 2) for n in (10, 120)}}


def g_temporal():
    ex = load("paper_numbers_extra.json")
    t01 = load("t01_summary.json")
    sp = load("t01_spatial.json")["common_mode"]
    ac = pd.DataFrame(ex["autocorrelation"])
    al = ex["allan"]
    return {"_source": src("paper_numbers_extra.json", "t01_summary.json", "t01_spatial.json"),
            "lag1_autocorr": {"median_max_abs": r(ac.lag1_median.abs().max(), 5),
                              "p05_min": r(ac.lag1_p05.min()), "p95_max": r(ac.lag1_p95.max())},
            "allan": {mid: {"regime": v["regime"], "adev_1frame_mm": r(v["adev_1frame_mm"]),
                            "adev_min_mm": r(v["adev_min_mm"]), "tau_min_s": r(v["tau_min_s"], 1),
                            "common_mode_ratio_at_100s": r(v["ratio_to_white_at_100s"], 2)} for mid, v in al.items()}
                     | {"T01_long": {k: r(v) for k, v in t01["allan_long"].items()}},
            "common_mode_ratio_range": [r(min(v["ratio_to_white_at_100s"] for v in al.values()), 2),
                                        r(max(v["ratio_to_white_at_100s"] for v in al.values()), 2)],
            "common_mode_t01": {"sd_mm": {k: r(v) for k, v in sp["sd_mm"].items()},
                                "corr_depth_vs_amplitude": {k: r(v) for k, v in sp["corr_depth_vs_amplitude"].items()},
                                "corr_long_vs_short": r(sp["corr_long_vs_short_depth"])}}


def g_accuracy_thermal():
    pn = load("paper_numbers.json")
    cs = load("campaign_summary.csv")
    bt = load("bias_vs_temperature.csv").set_index("measurement_id")
    t01 = load("t01_summary.json")
    sp = load("t01_spatial.json")
    rep = []
    for b in pn["between_within"]:
        mid = b["measurement_id"]
        resid = float(bt.loc[mid, "resid_sd_mm"])
        rep.append({"case": mid, "sd_between_mm": b["sd_between_mm"], "sd_expected_mm": b["sd_expected_mm"],
                    "ratio": b["ratio"], "resid_after_thermal_mm": r(resid),
                    "ratio_after_thermal": r(resid / b["sd_expected_mm"], 2),
                    "temp_slope_mm_per_c": r(bt.loc[mid, "slope_mm_per_c"])})
    reg = sp["regression"]
    return {"_source": src("campaign_summary.csv", "bias_vs_temperature.csv", "paper_numbers.json",
                           "t01_summary.json", "t01_spatial.json"),
            "bias_mm": {x.measurement_id: {"gt_mm": x.gt_mm, "bias_corr_mm": r(x.bias_corr_mm, 2),
                                           "gt_source": x.gt_source} for x in cs.itertuples()},
            "bias_caveat": "GT nominal sin confirmar (PENDIENTES.md, punto 2)",
            "repeatability": rep,
            "t01": {"temp_start_c": r(t01["temp_start_c"], 2), "temp_end_c": r(t01["temp_end_c"], 2),
                    "tau_min": r(t01["temp_fit"]["tau_min"], 2),
                    **{reg_: {"slope_mm_per_c": r(t01[reg_]["slope_mm_per_c"]), "r": r(t01[reg_]["r"], 3),
                              "depth_change_mm": r(t01[reg_]["depth_change_mm"], 3),
                              "stable_within_0p1mm_after_min": r(t01[reg_]["stable_within_0p1mm_after_min"], 1),
                              "sigma_mm": r(t01[reg_]["sigma_last_mm"], 3), "sigma_model_mm": r(t01[reg_]["sigma_model_mm"], 3),
                              "sigma_change_pct_per_c": r(t01[reg_]["sigma_change_pct_per_c"], 2)}
                       for reg_ in ("short", "long")}},
            "t01_exposure_vs_position": {"short_effect_mm_per_c": r(reg["beta_mm_per_c"][1]),
                                         "short_effect_se": r(reg["se"][1]),
                                         "rho2_effect_mm_per_c": r(reg["beta_mm_per_c"][2]),
                                         "rings": [{k: (r(v) if isinstance(v, float) else v) for k, v in g.items()
                                                    if not k.endswith("iqr")} for g in sp["overlap_rings"]]},
            "datasheet": DATASHEET}


def g_regime_operation():
    pn = load("paper_numbers.json")
    rt = load("runtime_check.json")
    ex = load("paper_numbers_extra.json")["v04_states"]
    return {"_source": src("paper_numbers.json", "paper_numbers_extra.json", "runtime_check.json", "campaign_summary.csv"),
            "pct_short": {x.measurement_id: r(x.pct_short, 2) for x in load("campaign_summary.csv").itertuples()},
            "single_frame_agreement": {"V03": r(rt["v03_agreement_mean"])}
                                      | {k: r(v["agreement_mean"]) for k, v in rt["other_distances"].items()},
            "v04_states": {"sigma_high_mm": r(pn["drift"]["v04_state_high"]["sigma_mm"], 3),
                           "sigma_low_mm": r(pn["drift"]["v04_state_low"]["sigma_mm"], 3),
                           "n_high": pn["drift"]["v04_state_high"]["n"], "n_low": pn["drift"]["v04_state_low"]["n"],
                           "noise_ratio": r(ex["noise_ratio_median"]), "amplitude_ratio": r(ex["amp_ratio_median"], 5),
                           "dz_mm": [r(ex["dz_left_mm"], 2), r(ex["dz_right_mm"], 2)]},
            "runtime": {"ms_per_frame": r(rt["timing"]["ms_per_frame_median"], 2),
                        "fraction_of_frame_period": r(rt["timing"]["fraction_of_frame_period"]),
                        "cpu": rt["cpu"], "image_shape": rt["timing"]["image_shape"]}}


GROUPS = {"dataset": g_dataset, "noise_model": g_noise_model, "calibration": g_calibration,
          "averaging_and_flatness": g_averaging, "temporal_structure": g_temporal,
          "accuracy_repeatability_thermal": g_accuracy_thermal, "regime_and_operation": g_regime_operation}

NOT_YET_MEASURED = {
    "ambient_light_sensitivity": "σ contra luz de fondo B a amplitud constante (prueba de luz L01–L04, D2)",
    "accuracy_vs_measured_gt": "sesgo contra GT medido y posible error cíclico (D1)",
    "reliability_diagram_ece": "ECE / diagrama de confiabilidad por cuantiles (calculable con datos actuales)",
}


def main() -> None:
    out = {"generated": dt.datetime.now().isoformat(timespec="seconds"),
           "sources_mtime": {n: dt.datetime.fromtimestamp((D / n).stat().st_mtime).isoformat(timespec="seconds")
                             for n in SOURCES if (D / n).exists()},
           "missing": {}}
    for name, fn in GROUPS.items():
        try:
            out[name] = fn()
        except (FileNotFoundError, KeyError) as exc:
            out["missing"][name] = f"{type(exc).__name__}: {exc}"
    out["not_yet_measured"] = NOT_YET_MEASURED
    OUT.write_text(json.dumps(out, indent=2, ensure_ascii=False, default=lambda v: v.item() if hasattr(v, "item") else str(v)),
                   encoding="utf-8")
    print(f"{OUT.relative_to(ROOT)}: {len(GROUPS) - len(out['missing'])}/{len(GROUPS)} grupos",
          "| faltan: " + ", ".join(out["missing"]) if out["missing"] else "")


if __name__ == "__main__":
    main()
