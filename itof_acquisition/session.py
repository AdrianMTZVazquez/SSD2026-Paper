"""Orquestación de una sesión completa. El notebook sólo llama a estas funciones.

Orden de una sesión (cada paso deja rastro en disco):
1. Validar configuración y crear ``rep_XX/`` (nunca reutiliza una carpeta).
2. Snapshot de configuración con el stream detenido y comparación con el
   snapshot revisado por el operador (si cambió, la sesión no arranca).
3. Captura de buffers estáticos de calibración (una vez).
4. ``metadata.json`` con estado ``in_progress``; ``quality_report.json`` con el
   diagnóstico previo; ``camera_config.json`` con la configuración original.
5. Streaming productor-consumidor a ``frames.h5`` + ``acquisition_log.csv``.
6. Snapshot posterior (temperaturas al final) y metadata final.
7. Verificación de integridad y estado final.
"""

from __future__ import annotations

import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from . import LAYOUT_VERSION, __version__
from .camera import (
    CHANNELS, CONFIDENCE_BIT_DOC, Backend, CameraError, channel_buffer_ids, config_fingerprint,
    capture_calibration_buffers, connect, device_info, load_backend, make_grabber,
    read_camera_config, software_versions, summarize_camera_config,
)
from .config import AcquisitionConfig, resolve_camera_ip, session_dir, validate_config, campaign_manifest_path
from .pipeline import AcquisitionSession, MemorySink, SessionStats, StopCondition
from .power import keep_awake
from .quality import quality_check
from .storage import (
    EventLog, H5FrameWriter, append_manifest_row, create_session_dir, utc_now_iso,
    write_json_atomic, write_json_exclusive,
)
from .verify import format_summary, manifest_row, verify_session

DISK_SAFETY_MARGIN_BYTES = 2 * 1024 ** 3


@dataclass
class CameraContext:
    backend: Backend
    device: Any
    ip: str
    ip_source: str
    info: dict[str, Any]
    versions: dict[str, Any]
    channel_ids: dict[str, Any] = field(default_factory=dict)


def open_camera(ip_override: str | None = None, simulated: bool = False) -> CameraContext:
    backend = load_backend(simulated=simulated)
    ip, source = resolve_camera_ip(ip_override)
    device = connect(backend, ip)
    info = device_info(device)
    if isinstance(info.get("device_type"), dict):
        raise CameraError(f"Sin respuesta del sensor en {ip} ({source}): {info['device_type']}")
    return CameraContext(backend, device, ip, source, info, software_versions(backend),
                         channel_buffer_ids(backend))


def snapshot_camera(ctx: CameraContext) -> dict[str, Any]:
    raw = read_camera_config(ctx.device)
    return {
        "captured_utc": utc_now_iso(),
        "fingerprint_sha256": config_fingerprint(raw),
        "summary": summarize_camera_config(raw),
        "raw_to_json": raw,
    }


def run_quality_check(ctx: CameraContext, n_frames: int = 50,
                      ground_truth_mm: float | None = None,
                      camera_snapshot: dict[str, Any] | None = None) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Diagnóstico con el MISMO pipeline que la adquisición, pero en memoria."""
    grabber, grabber_state = make_grabber(ctx.backend, ctx.device)
    sink = MemorySink()
    session = AcquisitionSession(grabber, list(ctx.channel_ids.values()), ctx.channel_ids, sink,
                                 StopCondition(frame_count=n_frames), queue_max_frames=n_frames + 8)
    stats = session.run()
    report = quality_check(sink.records, stats, ground_truth_mm,
                           camera_snapshot["summary"] if camera_snapshot else None)
    report["grabber"] = grabber_state
    report["captured_utc"] = utc_now_iso()
    report["requested_buffers"] = {k: str(v) for k, v in ctx.channel_ids.items()}
    return report, sink.records


def disk_check(output_root: Path, bytes_per_frame: int, cfg: AcquisitionConfig,
               measured_fps: float | None) -> dict[str, Any]:
    output_root = Path(output_root)
    output_root.mkdir(parents=True, exist_ok=True)
    usage = shutil.disk_usage(output_root)
    if cfg.frame_count is not None:
        frames = cfg.frame_count
    else:
        if not measured_fps:
            raise CameraError("Sin FPS medido no se puede estimar el espacio para la adquisición por duración.")
        frames = int(measured_fps * float(cfg.duration_s) * 1.05) + 1
    estimate = frames * int(bytes_per_frame)
    return {
        "path": str(output_root.resolve()),
        "free_bytes": usage.free,
        "total_bytes": usage.total,
        "estimated_frames": frames,
        "estimated_bytes_uncompressed": estimate,
        "safety_margin_bytes": DISK_SAFETY_MARGIN_BYTES,
        "sufficient": usage.free >= estimate + DISK_SAFETY_MARGIN_BYTES,
    }


def _progress_printer(stats: SessionStats) -> None:
    target = stats.requested_frames or f"{stats.requested_duration_s:g}s"
    print(f"  recibidos {stats.received_frames}/{target} | guardados {stats.stored_frames} | "
          f"faltantes(sensor) {stats.estimated_missing_frames} | cola máx {stats.max_queue_depth} | "
          f"timeouts {stats.timeouts}", flush=True)


def run_acquisition(ctx: CameraContext, cfg: AcquisitionConfig, *, reviewed_snapshot: dict[str, Any],
                    qc_report: dict[str, Any], compression: str | None = "lzf",
                    queue_max_frames: int = 256, frame_timeout_s: float = 1.0,
                    abort_after_no_frames_s: float = 10.0,
                    progress: Callable[[SessionStats], None] | None = _progress_printer,
                    append_to_manifest: bool = False) -> dict[str, Any]:
    """Ejecuta UNA sesión. Devuelve el reporte de verificación."""
    warnings = validate_config(cfg)
    if cfg.simulated != ctx.backend.simulated:
        raise CameraError("La configuración y el backend no coinciden en 'simulated'.")
    if qc_report.get("frames_received", 0) < 2:
        raise CameraError("El diagnóstico previo no recibió frames suficientes; repítalo.")
    disk = disk_check(cfg.output_root, qc_report["bytes_per_frame_uncompressed"], cfg,
                      qc_report.get("timing", {}).get("host_fps"))
    if not disk["sufficient"]:
        raise CameraError(f"Espacio insuficiente: {disk}")

    path = session_dir(cfg)
    create_session_dir(path)

    pre = snapshot_camera(ctx)
    if pre["fingerprint_sha256"] != reviewed_snapshot["fingerprint_sha256"]:
        write_json_exclusive(path / "camera_config.json", {"pre_acquisition": pre, "reviewed": reviewed_snapshot})
        write_json_exclusive(path / "metadata.json", {"status": "aborted_config_changed", "request": cfg.to_dict()})
        raise CameraError(
            "La configuración de la cámara cambió desde el snapshot revisado (Sección 3). "
            f"Sesión abortada; evidencia en {path}. Vuelva a ejecutar las Secciones 3-4."
        )
    write_json_exclusive(path / "camera_config.json", {"pre_acquisition": pre})

    calibration = capture_calibration_buffers(ctx.backend, ctx.device)
    channels_req = [c.name for c in CHANNELS if c.name in ctx.channel_ids]
    metadata: dict[str, Any] = {
        "status": "in_progress",
        "layout_version": LAYOUT_VERSION,
        "package_version": __version__,
        "request": {**cfg.to_dict(), "surface": cfg.spec.surface,
                    "nominal_distance_mm": cfg.spec.nominal_distance_mm,
                    "protocol_frames_per_repetition": cfg.spec.frames_per_repetition,
                    "protocol_duration_s": cfg.spec.duration_s},
        "config_warnings": warnings,
        "camera": {"ip": ctx.ip, "ip_source": ctx.ip_source, "info": ctx.info,
                   "config_fingerprint_sha256": pre["fingerprint_sha256"],
                   "config_summary": pre["summary"]},
        "software": ctx.versions,
        "requested_channels": channels_req,
        "channel_units": {c.name: c.unit for c in CHANNELS},
        "confidence_bits": CONFIDENCE_BIT_DOC,
        "processing": {
            "host_masking": False,
            "averaging": False, "denoising": False, "outlier_replacement": False,
            "spatial_smoothing": False, "depth_correction": False,
            "note": ("Values exactly as returned by ifm3dpy. Zeros in distance/XYZ where "
                     "confidence bit 0 is set are produced by the camera firmware."),
            "camera_side_processing": "see camera.config_summary.imager (filters as configured on device)",
        },
        "timestamps": {
            "reference_clock": "host (operator decision 2026-10-29); sensor timestamps stored as auxiliary info only",
            "sensor": "frames/sensor_timestamp_us (camera clock only if sensor_timestamp_n >= 2; not synchronized, epoch ~2000)",
            "host_wall": "frames/host_time_unix_ns (time.time_ns at SDK callback)",
            "host_monotonic": "frames/host_monotonic_ns (time.perf_counter_ns at SDK callback)",
            "loss_detection": "gaps in frames/sensor_frame_count (not host jitter)",
        },
        "calibration_buffers": {"captured": sorted(calibration["arrays"]),
                                "missing": calibration.get("missing"), "error": calibration.get("error")},
        "disk_check": disk,
        "start_utc": utc_now_iso(),
    }
    write_json_exclusive(path / "metadata.json", metadata)
    write_json_exclusive(path / "quality_report.json", {"pre_acquisition_quality_check": qc_report})

    log = EventLog(path / "acquisition_log.csv")
    writer = None
    stats: SessionStats | None = None
    try:
        writer = H5FrameWriter(
            path / "frames.h5", compression=compression,
            session_attrs={"campaign": cfg.campaign, "measurement_id": cfg.measurement_id,
                           "repetition": cfg.repetition, "ground_truth_mm": float(cfg.ground_truth_mm),
                           "simulated": bool(cfg.simulated)},
            calibration=calibration["arrays"],
        )
        grabber, grabber_state = make_grabber(ctx.backend, ctx.device)
        metadata["grabber"] = grabber_state
        stop = StopCondition(frame_count=cfg.frame_count, duration_s=cfg.duration_s)
        session = AcquisitionSession(
            grabber, list(ctx.channel_ids.values()), ctx.channel_ids, writer, stop, log=log,
            queue_max_frames=queue_max_frames, frame_timeout_s=frame_timeout_s,
            abort_after_no_frames_s=abort_after_no_frames_s,
            stabilization_delay_s=cfg.stabilization_delay_s, progress=progress,
        )
        metadata["pipeline"] = {"queue_max_frames": queue_max_frames, "frame_timeout_s": frame_timeout_s,
                                "abort_after_no_frames_s": abort_after_no_frames_s,
                                "compression": compression, "flush_every_frames": writer.flush_every_frames,
                                "flush_every_s": writer.flush_every_s}
        print(f"Adquiriendo en {path} ... (Interrupt detiene y conserva lo escrito)", flush=True)
        with keep_awake() as power_state:
            metadata["power"] = power_state
            if power_state.get("platform") == "win32" and not power_state.get("keep_awake"):
                print("AVISO: no se pudo bloquear la suspensión de Windows; desactívela a mano.", flush=True)
            stats = session.run()
        metadata["sensor_gaps_first_200"] = session.sensor_gaps[:200]
    finally:
        log.close()
        if writer is not None and not writer.closed:
            writer.close()
        metadata["end_utc"] = utc_now_iso()
        metadata["acquisition"] = stats.as_dict() if stats else {"termination": "failed_before_start"}
        metadata["channels_schema"] = writer.schema if writer is not None else {}
        metadata["status"] = "finished" if stats else "failed_before_start"
        write_json_atomic(path / "metadata.json", metadata)

    try:
        post = snapshot_camera(ctx)
        cam = {"pre_acquisition": pre, "post_acquisition": post,
               "config_unchanged_during_session": post["fingerprint_sha256"] == pre["fingerprint_sha256"]}
    except Exception as exc:
        cam = {"pre_acquisition": pre, "post_acquisition": {"unavailable": f"{type(exc).__name__}: {exc}"}}
    write_json_atomic(path / "camera_config.json", cam)
    metadata["camera"]["post_acquisition_temperatures"] = (
        cam["post_acquisition"].get("summary", {}).get("temperatures", "unavailable")
        if "summary" in cam["post_acquisition"] else "unavailable")
    metadata["camera"]["config_unchanged_during_session"] = cam.get("config_unchanged_during_session")
    write_json_atomic(path / "metadata.json", metadata)

    report = verify_session(path, full_read=True)
    if cam.get("config_unchanged_during_session") is False:
        report["final_status"] = "COMPLETED_WITH_ANOMALIES" if report["final_status"] == "SUCCESS" else report["final_status"]
        report.setdefault("failed_checks", []).append(
            {"check": "camera_config_unchanged", "passed": False, "integrity": False,
             "detail": "fingerprint changed between pre and post snapshots"})
    write_json_atomic(path / "quality_report.json",
                      {"pre_acquisition_quality_check": qc_report, "post_acquisition_verification": report})
    metadata["final_status"] = report["final_status"]
    write_json_atomic(path / "metadata.json", metadata)
    if append_to_manifest:
        append_manifest_row(campaign_manifest_path(cfg), manifest_row(report))
    print(format_summary(report))
    return report
