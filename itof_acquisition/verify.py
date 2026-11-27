"""Verificación de adquisiciones guardadas (Secciones 8 y 9).

Se puede ejecutar sobre cualquier sesión previa: sólo lee archivos.

Estados finales
---------------
SUCCESS                  integridad verificada, frames almacenados == solicitados,
                         sin frames perdidos estimados ni anomalías.
COMPLETED_WITH_ANOMALIES integridad verificada pero con saltos del contador del
                         sensor, timeouts, frames incompletos o desviaciones.
INCOMPLETE               integridad verificada, menos frames/duración que lo pedido
                         (p. ej. interrupción del operador).
INTEGRITY_FAILED         algún chequeo de integridad falló o no pudo ejecutarse.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import numpy as np

from .camera import BIT_INVALID, CHANNELS, timestamp_source

PER_FRAME = ("frame_index", "sensor_frame_count", "sensor_timestamp_us", "sensor_timestamp_n",
             "host_time_unix_ns", "host_monotonic_ns", "channel_present", "n_invalid_pixels")
REQUIRED_FILES = ("frames.h5", "metadata.json", "camera_config.json", "acquisition_log.csv",
                  "quality_report.json")


class _Checks:
    def __init__(self) -> None:
        self.items: list[dict[str, Any]] = []

    def add(self, name: str, ok: bool, detail: Any = "", integrity: bool = True,
            informational: bool = False) -> bool:
        """``informational``: se reporta pero no cambia el estado final."""
        self.items.append({"check": name, "passed": bool(ok), "integrity": integrity and not informational,
                           "informational": informational, "detail": detail})
        return ok

    @property
    def integrity_ok(self) -> bool:
        return all(i["passed"] for i in self.items if i["integrity"])

    @property
    def anomalies(self) -> list[dict[str, Any]]:
        return [i for i in self.items if not i["passed"] and not i["integrity"] and not i["informational"]]


def verify_session(session: Path, *, full_read: bool = True, block: int = 200) -> dict[str, Any]:
    """Verifica una sesión. ``full_read`` lee todos los frames (confirma que
    el archivo es legible de principio a fin y calcula estadísticas de validez)."""
    import h5py

    session = Path(session)
    checks = _Checks()
    report: dict[str, Any] = {"session_path": str(session)}

    for name in REQUIRED_FILES:
        checks.add(f"file_exists:{name}", (session / name).is_file(),
                   integrity=name in ("frames.h5", "metadata.json"))
    try:
        meta = json.loads((session / "metadata.json").read_text(encoding="utf-8"))
    except Exception as exc:
        checks.add("metadata_readable", False, f"{type(exc).__name__}: {exc}")
        meta = {}
    request = meta.get("request", {})
    acq = meta.get("acquisition", {})
    report["request"] = request

    counts: dict[str, Any] = {
        "requested_frames": request.get("frame_count"),
        "requested_duration_s": request.get("duration_s"),
        "received_frames": acq.get("received_frames"),
        "stored_frames": None,
        "estimated_missing_frames": None,
    }
    try:
        with h5py.File(session / "frames.h5", "r", libver="latest", swmr=True) as f:
            committed = int(f["session/committed_frames"][()])
            counts["stored_frames"] = committed
            grp = f["frames"]
            lengths = {k: grp[k].shape[0] for k in grp}
            checks.add("datasets_length_consistent",
                       all(v >= committed for v in lengths.values()),
                       {"committed": committed, "lengths": lengths})
            checks.add("datasets_trimmed_to_committed",
                       all(v == committed for v in lengths.values()),
                       "longer datasets mean the session did not close normally; "
                       "use /session/committed_frames", integrity=False)
            missing_ds = [k for k in PER_FRAME if k not in grp]
            checks.add("per_frame_metadata_present", not missing_ds, missing_ds)

            image_channels = [c.name for c in CHANNELS if c.name in grp]
            expected = meta.get("channels_schema", {})
            schema_issues = []
            for name, spec in expected.items():
                if name not in grp:
                    schema_issues.append(f"{name}: missing")
                    continue
                ds = grp[name]
                if list(ds.shape[1:]) != list(spec["shape"]) or str(ds.dtype) != spec["dtype"]:
                    schema_issues.append(f"{name}: {ds.shape[1:]}/{ds.dtype} != {spec['shape']}/{spec['dtype']}")
            checks.add("dimensions_and_dtypes_match_metadata", not schema_issues and bool(expected),
                       schema_issues or "ok")
            requested_channels = set(meta.get("requested_channels", []))
            absent = sorted(requested_channels - set(image_channels))
            checks.add("all_requested_channels_stored", not absent, absent, integrity=False)

            n = committed
            idx = grp["frame_index"][:n]
            checks.add("frame_index_contiguous", bool(np.array_equal(idx, np.arange(n, dtype=idx.dtype))))
            mono = grp["host_monotonic_ns"][:n]
            # Integridad: el orden temporal del host nunca retrocede. Pasos iguales
            # sólo indican frames entregados en ráfaga (resolución del reloj).
            checks.add("host_monotonic_non_decreasing", bool(np.all(np.diff(mono) >= 0)) if n > 1 else n == 1)
            checks.add("host_monotonic_strictly_increasing", bool(np.all(np.diff(mono) > 0)) if n > 1 else True,
                       {"equal_steps": int(np.sum(np.diff(mono) == 0)) if n > 1 else 0}, integrity=False)
            wall = grp["host_time_unix_ns"][:n]
            checks.add("host_wall_clock_non_decreasing", bool(np.all(np.diff(wall) >= 0)) if n > 1 else True,
                       "wall clock may jump if NTP adjusts; monotonic clock is authoritative", integrity=False)

            n_ts = grp["sensor_timestamp_n"][:n]
            sources = sorted({timestamp_source(int(v)) for v in np.unique(n_ts)})
            report["sensor_timestamp_source"] = sources
            sensor_ts = grp["sensor_timestamp_us"][:n, 0]
            # Referencia temporal PRINCIPAL = reloj del host. El timestamp del
            # sensor se conserva en el archivo sólo como información adicional.
            if sources == ["sensor_clock"] and n > 1:
                sd = np.diff(sensor_ts)
                checks.add("sensor_timestamps_strictly_increasing", bool(np.all(sd > 0)),
                           {"non_positive_steps": int(np.sum(sd <= 0))}, informational=True)
            else:
                checks.add("sensor_timestamps_from_sensor_clock", False, sources, informational=True)

            fc = grp["sensor_frame_count"][:n].astype(np.int64)
            deltas = np.diff(fc) % (2 ** 32)
            gaps = (deltas > 1) & (deltas < 2 ** 31)
            missing = int(np.sum(deltas[gaps] - 1))
            counts["estimated_missing_frames"] = missing
            report["sensor_gaps"] = [
                {"after_frame_index": int(i), "previous": int(fc[i]), "current": int(fc[i + 1]),
                 "estimated_missing": int(deltas[i] - 1)}
                for i in np.flatnonzero(gaps)[:200]
            ]
            checks.add("no_sensor_frame_gaps", missing == 0,
                       {"gap_events": int(gaps.sum()), "estimated_missing": missing}, integrity=False)
            anomalies = int(np.sum((deltas == 0) | (deltas >= 2 ** 31)))
            checks.add("sensor_counter_monotonic", anomalies == 0, {"repeated_or_decreasing": anomalies},
                       integrity=False)

            present = grp["channel_present"][:n]
            checks.add("no_incomplete_frames", bool(present.all()),
                       {"frames_with_missing_channel": int((~present.all(axis=1)).sum())}, integrity=False)

            duration_host = (mono[-1] - mono[0]) / 1e9 if n > 1 else 0.0
            timing: dict[str, Any] = {
                "host_duration_s": duration_host,
                "host_effective_fps": (n - 1) / duration_host if duration_host > 0 else None,
            }
            if sources == ["sensor_clock"] and n > 1:
                dur_s = (sensor_ts[-1] - sensor_ts[0]) / 1e6
                timing["sensor_duration_s"] = dur_s
                timing["sensor_effective_fps"] = (n - 1) / dur_s if dur_s > 0 else None
                timing["sensor_interval_ms_median"] = float(np.median(np.diff(sensor_ts)) / 1e3)
            timing["host_interval_ms_median"] = float(np.median(np.diff(mono)) / 1e6) if n > 1 else None
            report["timing"] = timing

            n_invalid = grp["n_invalid_pixels"][:n].astype(np.int64)
            if full_read and n:
                read_errors = []
                invalid_recomputed = np.zeros(n, dtype=np.int64)
                for name in image_channels:
                    ds = grp[name]
                    try:
                        for s in range(0, n, block):
                            chunk = ds[s:min(n, s + block)]
                            if name == "confidence":
                                invalid_recomputed[s:s + len(chunk)] = np.count_nonzero(
                                    (chunk.reshape(len(chunk), -1) & (1 << BIT_INVALID)), axis=1)
                    except Exception as exc:
                        read_errors.append(f"{name}: {type(exc).__name__}: {exc}")
                checks.add("all_frames_readable", not read_errors, read_errors or f"{n} frames x {len(image_channels)} channels")
                if "confidence" in grp:
                    checks.add("n_invalid_pixels_consistent_with_confidence",
                               bool(np.array_equal(invalid_recomputed, n_invalid)))
            if "confidence" in grp and n:
                npx = int(np.prod(grp["confidence"].shape[1:]))
                pct = 100.0 * n_invalid / npx
                report["invalid_pixels_pct"] = {
                    "mean": float(pct.mean()), "min": float(pct.min()), "max": float(pct.max()),
                    "pixels_per_frame": npx,
                }
            if "illumination_temp_c" in grp and n:
                from .quality import temperature_plausibility

                t = grp["illumination_temp_c"][:n]
                report["illumination_temp_c"] = {"first": float(t[0]), "last": float(t[-1]),
                                                 "min": float(t.min()), "max": float(t.max())}
                cfg_temps = meta.get("camera", {}).get("config_summary", {}).get("temperatures")
                tcheck = temperature_plausibility(t, cfg_temps)
                report["illumination_temp_check"] = tcheck
                checks.add("illumination_temperature_plausible", tcheck["plausible"],
                           tcheck["issues"] or "ok", integrity=False)
            else:
                checks.add("illumination_temperature_recorded", False,
                           "ILLUMINATION_TEMP not stored", integrity=False)
    except Exception as exc:
        checks.add("frames_h5_readable", False, f"{type(exc).__name__}: {exc}")

    # --- metadatos vs. experimento solicitado ---------------------------------
    for key in ("campaign", "measurement_id", "repetition", "ground_truth_mm"):
        if key in request:
            checks.add(f"metadata_has:{key}", request.get(key) is not None, request.get(key))
    path_ok = (request.get("measurement_id", "") in str(session)
               and f"rep_{int(request.get('repetition', 0)):02d}" in session.name)
    checks.add("session_path_matches_request", path_ok, session.name)
    if acq:
        checks.add("metadata_stored_matches_h5", acq.get("stored_frames") == counts["stored_frames"],
                   {"metadata": acq.get("stored_frames"), "h5": counts["stored_frames"]})
    checks.add("no_frames_rejected", not acq.get("rejected_frames"), acq.get("rejected_frames"),
               integrity=False)
    checks.add("no_timeouts", not acq.get("timeouts"), acq.get("timeouts"), integrity=False)
    checks.add("no_extraction_failures", not acq.get("extraction_failures"),
               acq.get("extraction_failures"), integrity=False)

    log_events = _log_counts(session / "acquisition_log.csv")
    report["log_event_counts"] = log_events
    checks.add("log_readable", log_events is not None, integrity=False)

    # --- completitud -----------------------------------------------------------
    stored = counts["stored_frames"] or 0
    if counts["requested_frames"] is not None:
        complete = stored == counts["requested_frames"]
        checks.add("stored_equals_requested", complete,
                   {"requested": counts["requested_frames"], "stored": stored}, integrity=False)
    else:
        dur = report.get("timing", {}).get("host_duration_s") or 0
        req = counts["requested_duration_s"] or 0
        # el último intervalo no se cuenta en (último - primero): tolerancia de 1 s
        complete = dur >= req - 1.0
        checks.add("duration_reached", complete, {"requested_s": req, "recorded_s": dur}, integrity=False)

    report["counts"] = counts
    report["checks"] = checks.items
    report["integrity_verified"] = checks.integrity_ok
    if not checks.integrity_ok:
        status = "INTEGRITY_FAILED"
    elif not complete:
        status = "INCOMPLETE"
    elif checks.anomalies:
        status = "COMPLETED_WITH_ANOMALIES"
    else:
        status = "SUCCESS"
    report["final_status"] = status
    report["failed_checks"] = [i for i in checks.items if not i["passed"]]
    return report


def _log_counts(path: Path) -> dict[str, int] | None:
    try:
        counts: dict[str, int] = {}
        with path.open(encoding="utf-8", newline="") as stream:
            for row in csv.DictReader(stream):
                counts[row["event"]] = counts.get(row["event"], 0) + 1
        return counts
    except Exception:
        return None


def format_summary(report: dict[str, Any]) -> str:
    """Resumen conciso de la Sección 9."""
    req = report.get("request", {})
    c = report.get("counts", {})
    t = report.get("timing", {})
    inv = report.get("invalid_pixels_pct", {})
    fps = t.get("host_effective_fps")
    fps_src = "reloj del PC"
    dur = t.get("host_duration_s")
    lines = [
        "=" * 64,
        f"Campaña / ID        : {req.get('campaign')} / {req.get('measurement_id')}",
        f"Ground Truth        : {req.get('ground_truth_mm')} mm",
        f"Repetición          : {req.get('repetition')}",
        f"Frames solicitados  : {c.get('requested_frames') if c.get('requested_frames') is not None else str(c.get('requested_duration_s')) + ' s (duración)'}",
        f"Frames recibidos    : {c.get('received_frames')}",
        f"Frames almacenados  : {c.get('stored_frames')}",
        f"Faltantes estimados : {c.get('estimated_missing_frames')} (contador del sensor)",
        f"Duración            : {dur:.2f} s" if dur else "Duración            : n/d",
        f"FPS efectivo        : {fps:.3f} ({fps_src})" if fps else "FPS efectivo        : n/d",
        f"Saltos detectados   : {len(report.get('sensor_gaps', []))}",
        (f"Píxeles inválidos   : media {inv.get('mean'):.2f}% (min {inv.get('min'):.2f}%, max {inv.get('max'):.2f}%)"
         if inv else "Píxeles inválidos   : n/d"),
        f"Tiempo de referencia: reloj del PC (sensor guardado como info: {report.get('sensor_timestamp_source')})",
        f"Ruta                : {report.get('session_path')}",
        f"ESTADO FINAL        : {report.get('final_status')}",
    ]
    for item in report.get("failed_checks", []):
        if item.get("informational"):
            continue
        tag = "INTEGRIDAD" if item["integrity"] else "anomalía"
        lines.append(f"  - [{tag}] {item['check']}: {item['detail']}")
    lines.append("=" * 64)
    return "\n".join(lines)


def manifest_row(report: dict[str, Any]) -> dict[str, Any]:
    req = report.get("request", {})
    c = report.get("counts", {})
    t = report.get("timing", {})
    return {
        "session_path": report.get("session_path"),
        "campaign": req.get("campaign"),
        "measurement_id": req.get("measurement_id"),
        "repetition": req.get("repetition"),
        "ground_truth_mm": req.get("ground_truth_mm"),
        "requested_frames": c.get("requested_frames"),
        "requested_duration_s": c.get("requested_duration_s"),
        "stored_frames": c.get("stored_frames"),
        "estimated_missing_frames": c.get("estimated_missing_frames"),
        "sensor_effective_fps": t.get("sensor_effective_fps"),
        "host_effective_fps": t.get("host_effective_fps"),
        "mean_invalid_pct": report.get("invalid_pixels_pct", {}).get("mean"),
        "final_status": report.get("final_status"),
        "simulated": req.get("simulated"),
    }
