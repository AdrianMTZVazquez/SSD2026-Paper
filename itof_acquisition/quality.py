"""Diagnóstico previo a la adquisición (Sección 4).

Los indicadores de saturación y de exposición provienen EXCLUSIVAMENTE de los
bits documentados de CONFIDENCE_IMAGE; no se usan umbrales arbitrarios de
amplitud. Los frames de diagnóstico no se escriben en el dataset científico.
"""

from __future__ import annotations

from typing import Any, Mapping

import numpy as np

from .camera import (
    BIT_BAD_AB_SYM, BIT_CLIPPED, BIT_INVALID, BIT_LOW_AMPLITUDE, BIT_SATURATED,
    BIT_SUSPECT, EXPOSURE_INDICATOR_LABELS, bit_mask, exposure_indicator, timestamp_source,
)
from .pipeline import SessionStats, records_to_arrays


def _describe(values: np.ndarray) -> dict[str, float | None]:
    values = np.asarray(values, dtype=np.float64)
    if values.size == 0:
        return {k: None for k in ("min", "p01", "p50", "p99", "max", "mean", "std")}
    return {
        "min": float(values.min()), "p01": float(np.percentile(values, 1)),
        "p50": float(np.median(values)), "p99": float(np.percentile(values, 99)),
        "max": float(values.max()), "mean": float(values.mean()), "std": float(values.std()),
    }


def frame_interval_stats(arrays: Mapping[str, np.ndarray]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    host = np.diff(arrays["host_monotonic_ns"]) / 1e6
    out["host_interval_ms"] = _describe(host)
    out["host_fps"] = float(1000.0 / host.mean()) if host.size and host.mean() > 0 else None
    n_ts = arrays["sensor_timestamp_n"]
    sources = sorted({timestamp_source(int(n)) for n in n_ts})
    out["sensor_timestamp_source"] = sources
    if sources == ["sensor_clock"]:
        sensor = np.diff(arrays["sensor_timestamp_us"]) / 1e3
        out["sensor_interval_ms"] = _describe(sensor)
        out["sensor_fps"] = float(1000.0 / sensor.mean()) if sensor.size and sensor.mean() > 0 else None
        out["sensor_timestamps_monotonic"] = bool(np.all(sensor > 0))
    else:
        out["sensor_interval_ms"] = "unavailable (timestamps are not from the sensor clock)"
        out["sensor_fps"] = None
    counts = arrays["sensor_frame_count"]
    deltas = np.diff(counts) % (2 ** 32)
    out["sensor_frame_count_deltas"] = {int(k): int(v) for k, v in zip(*np.unique(deltas, return_counts=True))}
    out["estimated_missing_frames"] = int(np.sum(np.where((deltas > 1) & (deltas < 2 ** 31), deltas - 1, 0)))
    return out


def confidence_stats(conf: np.ndarray) -> dict[str, Any]:
    n = conf.size
    pct = lambda m: 100.0 * float(np.count_nonzero(m)) / n  # noqa: E731
    exp = exposure_indicator(conf)
    values, counts = np.unique(exp, return_counts=True)
    return {
        "pct_invalid_bit0": pct(bit_mask(conf, BIT_INVALID)),
        "pct_valid": 100.0 - pct(bit_mask(conf, BIT_INVALID)),
        "pct_saturated_bit1": pct(bit_mask(conf, BIT_SATURATED)),
        "pct_bad_ab_symmetry_bit2": pct(bit_mask(conf, BIT_BAD_AB_SYM)),
        "pct_low_amplitude_bit3": pct(bit_mask(conf, BIT_LOW_AMPLITUDE)),
        "pct_clipped_bit6": pct(bit_mask(conf, BIT_CLIPPED)),
        "pct_suspect_bit7": pct(bit_mask(conf, BIT_SUSPECT)),
        "exposure_indicator_bits54_pct": {
            EXPOSURE_INDICATOR_LABELS[int(v)]: 100.0 * int(c) / n for v, c in zip(values, counts)
        },
        "distinct_confidence_values": [int(v) for v in np.unique(conf)[:64]],
        "confidence_dtype": str(conf.dtype),
    }


TEMP_PLAUSIBLE_C = (-20.0, 100.0)
TEMP_MAX_STEP_C = 2.0  # salto máximo creíble entre frames consecutivos


def _to_float(value: Any) -> float | None:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def temperature_plausibility(temps: np.ndarray, config_temperatures: Any = None) -> dict[str, Any]:
    """Verifica que ILLUMINATION_TEMP sea una temperatura real.

    ifm3d v1.7.0 (o3d_organizer.cpp) extrae este valor en una posición FIJA de
    bytes desde el final del paquete PCIC sin comprobar la etiqueta
    ``temp_illu``: si el firmware no la enviara, el SDK devolvería 4 bytes de
    otro dato sin aviso. No se puede leer la etiqueta desde Python; por eso se
    exige rango físico, continuidad temporal y, si existe, concordancia con
    la temperatura de ``to_json()``. Sólo informa; nunca modifica datos.
    """
    temps = np.asarray(temps, dtype=np.float64)
    out: dict[str, Any] = {"n": int(temps.size), "issues": []}
    if temps.size == 0:
        out["issues"].append("sin valores")
        out["plausible"] = False
        return out
    finite = np.isfinite(temps)
    if not finite.all():
        out["issues"].append(f"{int((~finite).sum())} valores no finitos")
    lo, hi = TEMP_PLAUSIBLE_C
    in_range = finite & (temps >= lo) & (temps <= hi)
    if not in_range.all():
        out["issues"].append(f"{int((~in_range).sum())} valores fuera de [{lo:g}, {hi:g}] °C")
    # Bytes de imagen int16 leídos como float32 suelen dar subnormales (~1e-40):
    # caen "en rango" pero no son una temperatura de iluminación real.
    near_zero = finite & (np.abs(temps) < 0.01)
    if near_zero.any():
        out["issues"].append(f"{int(near_zero.sum())} valores ≈ 0 °C (probable lectura de otros bytes)")
    if temps.size > 1:
        step = np.abs(np.diff(temps[finite])) if finite.sum() > 1 else np.array([])
        out["max_step_c"] = float(step.max()) if step.size else None
        if step.size and step.max() > TEMP_MAX_STEP_C:
            out["issues"].append(f"salto entre frames de {step.max():.3g} °C (> {TEMP_MAX_STEP_C:g})")
    out["first_c"], out["last_c"] = float(temps[0]), float(temps[-1])
    if isinstance(config_temperatures, Mapping):
        illu = {k: _to_float(v) for k, v in config_temperatures.items() if "illu" in k.lower()}
        illu = {k: v for k, v in illu.items() if v is not None and v < 3276.0}
        out["config_illumination_temperatures_c"] = illu
        if illu and finite.any():
            median = float(np.median(temps[finite]))
            diffs = {k: median - v for k, v in illu.items()}
            out["median_minus_config_c"] = diffs
            if min(abs(d) for d in diffs.values()) > 5.0:
                out["issues"].append(f"difiere > 5 °C de to_json(): {diffs}")
    else:
        out["config_illumination_temperatures_c"] = "unavailable"
    out["plausible"] = not out["issues"]
    return out


def quality_check(records: list[Mapping[str, Any]], stats: SessionStats,
                  ground_truth_mm: float | None = None,
                  config_summary: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Resumen del diagnóstico. ``records`` viene de un ``MemorySink``."""
    timing_arrays = records_to_arrays(records)
    # Estadísticas por píxel sólo con frames completos (todos los canales alineados).
    complete = [r for r in records if not r["missing"]]
    arrays = records_to_arrays(complete)
    report: dict[str, Any] = {
        "frames_requested": stats.requested_frames,
        "frames_received": stats.received_frames,
        "frames_stored_in_memory": len(records),
        "extraction_failures": stats.extraction_failures,
        "incomplete_frames": stats.incomplete_frames,
        "timeouts": stats.timeouts,
        "termination": stats.termination,
        "errors": list(stats.errors),
        "warnings": [],
    }
    if len(complete) < 2:
        report["warnings"].append("Menos de 2 frames completos: no se puede evaluar el diagnóstico.")
        report["status"] = "REVIEW"
        return report
    report["channels"] = {
        k: {"shape": list(v.shape[1:]), "dtype": str(v.dtype)}
        for k, v in arrays.items() if k in complete[0]["channels"]
    }
    report["timing"] = frame_interval_stats(timing_arrays)
    report["timing"]["reference_clock"] = "host"
    if report["timing"]["sensor_timestamp_source"] != ["sensor_clock"]:
        report.setdefault("notes", []).append(
            "Timestamps del SDK no provienen del reloj del sensor "
            f"({report['timing']['sensor_timestamp_source']}); la referencia es el reloj del PC.")
    if report["timing"]["estimated_missing_frames"]:
        report["warnings"].append(
            f"El contador del sensor indica {report['timing']['estimated_missing_frames']} "
            "frames no recibidos durante el diagnóstico.")

    if "confidence" in arrays:
        conf = arrays["confidence"]
        report["confidence"] = confidence_stats(conf)
        valid = ~bit_mask(conf, BIT_INVALID)
        per_frame_valid = 100.0 * valid.reshape(len(conf), -1).mean(axis=1)
        report["confidence"]["pct_valid_per_frame"] = _describe(per_frame_valid)
        report.setdefault("notes", [])
        if report["confidence"]["exposure_indicator_bits54_pct"].get("unused", 0.0) == 100.0:
            report["notes"].append(
                "Bits [5:4] de confianza = 00 en todos los píxeles: este firmware no reporta el "
                "indicador de exposición por píxel; el modo de exposición NO es decodificable "
                "desde la confianza (usar exposure_times_us por frame).")
        if report["confidence"]["pct_saturated_bit1"] > 0:
            report["warnings"].append(
                f"{report['confidence']['pct_saturated_bit1']:.3f}% de píxeles con bit de saturación.")
    else:
        valid = None
        report["warnings"].append("CONFIDENCE_IMAGE no recibido: no se puede evaluar validez.")

    for name in ("z", "radial_distance"):
        if name in arrays:
            data = arrays[name]
            sel = data[valid] if valid is not None else data.ravel()
            report[f"{name}_valid_range"] = _describe(sel)
            if ground_truth_mm and sel.size:
                report[f"{name}_median_minus_gt_mm"] = float(np.median(sel) - ground_truth_mm)
    for name in ("amplitude", "norm_amplitude"):
        if name in arrays:
            data = arrays[name]
            report[f"{name}_distribution_all_pixels"] = _describe(data.ravel())
            if valid is not None:
                report[f"{name}_distribution_valid_pixels"] = _describe(data[valid])
    if "exposure_times_us" in arrays:
        uniq = np.unique(arrays["exposure_times_us"], axis=0)
        report["exposure_times_us_unique"] = uniq.tolist()
        if len(uniq) > 1:
            report["warnings"].append("Los tiempos de exposición cambian entre frames (¿auto-exposición?).")
    if "illumination_temp_c" in arrays:
        report["illumination_temp_c"] = _describe(arrays["illumination_temp_c"])
        check = temperature_plausibility(
            arrays["illumination_temp_c"],
            (config_summary or {}).get("temperatures") if config_summary else None)
        report["illumination_temp_check"] = check
        if not check["plausible"]:
            report["warnings"].append("ILLUMINATION_TEMP no plausible: " + "; ".join(check["issues"]))
    else:
        report["warnings"].append("ILLUMINATION_TEMP no recibido: no habrá temperatura por frame.")
    if "exposure_times_us" in arrays and config_summary:
        cfg_exp = _to_float((config_summary.get("imager") or {}).get("ExposureTime"))
        frame_exp = [int(v) for v in np.unique(arrays["exposure_times_us"])]
        report["exposure_vs_config"] = {"config_ExposureTime_us": cfg_exp, "frame_values_us": frame_exp}
        if cfg_exp is not None and int(cfg_exp) not in frame_exp:
            report["warnings"].append(
                f"ExposureTime de to_json() ({cfg_exp:g} µs) no aparece en EXPOSURE_TIME por frame "
                f"{frame_exp}: revisar decodificación (mismo mecanismo de bytes fijos que la temperatura).")
    report["bytes_per_frame_uncompressed"] = int(sum(np.asarray(v).nbytes for v in complete[0]["channels"].values()))
    report["status"] = "OK" if not report["warnings"] and not report["errors"] else "REVIEW"
    return report


def plot_quality(records: list[Mapping[str, Any]], frame: int = 0):
    """Las cinco figuras de diagnóstico requeridas en una sola figura."""
    import matplotlib.pyplot as plt

    timing_arrays = records_to_arrays(records)
    arrays = records_to_arrays([r for r in records if not r["missing"]])
    fig, axes = plt.subplots(2, 3, figsize=(16, 9))
    conf = arrays.get("confidence")
    valid = None if conf is None else ~bit_mask(conf[frame], BIT_INVALID)

    def show(ax, img, title, cmap, label):
        im = ax.imshow(img, cmap=cmap)
        ax.set_title(title, fontsize=9)
        ax.axis("off")
        fig.colorbar(im, ax=ax, fraction=0.046, label=label)

    if "z" in arrays:
        z = arrays["z"][frame].astype(float)
        show(axes[0, 0], np.where(valid, z, np.nan) if valid is not None else z,
             f"Z axial (frame {frame}; inválidos en blanco)", "viridis", "mm")
    amp_key = "amplitude" if "amplitude" in arrays else "norm_amplitude"
    if amp_key in arrays:
        show(axes[0, 1], arrays[amp_key][frame], f"{amp_key} (frame {frame})", "gray", "u.a. sensor")
        ax = axes[0, 2]
        data = arrays[amp_key].ravel()
        ax.hist(data, bins=200, color="0.3", label="todos")
        if conf is not None:
            ax.hist(arrays[amp_key][~bit_mask(conf, BIT_INVALID)], bins=200, alpha=0.6, label="válidos")
        ax.set_yscale("log")
        ax.set_title(f"Histograma de {amp_key} ({len(records)} frames)", fontsize=9)
        ax.legend(fontsize=8)
    if valid is not None:
        ax = axes[1, 0]
        ax.imshow(valid, cmap="gray", vmin=0, vmax=1)
        ax.set_title(f"Válido (bit0=0) blanco | {100 * valid.mean():.2f}% válido", fontsize=9)
        ax.axis("off")
        axes[1, 1].imshow(exposure_indicator(conf[frame]), cmap="tab10", vmin=0, vmax=9)
        axes[1, 1].set_title("Indicador de exposición bits[5:4] (0 unused,1 short,2 mid,3 long)", fontsize=8)
        axes[1, 1].axis("off")
    ax = axes[1, 2]
    host = np.diff(timing_arrays["host_monotonic_ns"]) / 1e6
    ax.hist(host, bins=40, alpha=0.7, label="host Δt")
    if np.all(timing_arrays["sensor_timestamp_n"] >= 2):
        ax.hist(np.diff(timing_arrays["sensor_timestamp_us"]) / 1e3, bins=40, alpha=0.7, label="sensor Δt")
    ax.set_xlabel("ms")
    ax.set_title("Distribución del intervalo entre frames", fontsize=9)
    ax.legend(fontsize=8)
    fig.tight_layout()
    return fig
