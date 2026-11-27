"""Modo por lotes: todas las repeticiones pendientes de UNA medición, seguidas.

Pensado para la validación (50 reps x 120 frames a la misma distancia). Cada
repetición sigue siendo una sesión completa e independiente (``run_acquisition``:
carpeta propia, snapshot pre/post, verificación, fila en el manifiesto).

Lo que se comparte entre repeticiones del lote:

* el snapshot de configuración revisado por el operador (Sección 3): cada
  repetición compara la huella contra él y aborta si la cámara cambió;
* el GT (el objetivo no se mueve dentro de un lote);
* el diagnóstico previo (Sección 4), salvo ``qc_each_rep=True``.

El lote se detiene en cuanto una repetición no termina en ``SUCCESS`` (o en
``DONE_STATUSES`` si ``stop_on_anomaly=False``), ante un Interrupt, o al
completar las repeticiones de la medición. Nunca cambia de medición.
"""

from __future__ import annotations

import contextlib
import io
import time
import traceback
import uuid
from dataclasses import replace
from typing import Any

from .config import AcquisitionConfig, session_dir
from .planner import DONE_STATUSES, campaign_slots, plan_next_acquisition
from .power import keep_awake
from .session import CameraContext, run_acquisition, run_quality_check
from .storage import utc_now_iso
from .verify import format_summary


def pending_in_measurement(cfg: AcquisitionConfig) -> list[int]:
    """Repeticiones aún no hechas de la medición de ``cfg`` (en disco)."""
    return [s.repetition for s in campaign_slots(cfg.output_root, cfg.simulated)
            if s.spec.measurement_id == cfg.measurement_id and not s.done]


def run_batch(ctx: CameraContext, cfg: AcquisitionConfig, *, reviewed_snapshot: dict[str, Any],
              qc_report: dict[str, Any], max_reps: int | None = None, qc_each_rep: bool = False,
              qc_frames: int = 50, pause_between_s: float = 0.0, stop_on_anomaly: bool = True,
              append_to_manifest: bool = True, queue_max_frames: int = 256) -> list[dict[str, Any]]:
    """Adquiere las repeticiones pendientes de ``cfg.measurement_id``.

    ``cfg`` es la configuración de la Sección 2 (su GT y parámetros se reutilizan;
    sólo cambia ``repetition``). Devuelve una fila resumen por repetición.
    """
    batch_id = f"{cfg.measurement_id}-{utc_now_iso()[:19].replace(':', '')}-{uuid.uuid4().hex[:6]}"
    ok_statuses = {"SUCCESS"} if stop_on_anomaly else set(DONE_STATUSES)
    rows: list[dict[str, Any]] = []
    t_batch = time.time()
    print(f"Lote {batch_id}: {cfg.measurement_id} | GT {cfg.ground_truth_mm:g} mm | "
          f"QC {'por repetición' if qc_each_rep else 'compartido (inicio del lote)'}", flush=True)
    awake = keep_awake()          # también entre repeticiones (pausas y diagnóstico)
    awake.__enter__()
    try:
        return _run_batch_loop(ctx, cfg, batch_id, ok_statuses, rows, t_batch, reviewed_snapshot=reviewed_snapshot,
                               qc_report=qc_report, max_reps=max_reps, qc_each_rep=qc_each_rep,
                               qc_frames=qc_frames, pause_between_s=pause_between_s,
                               append_to_manifest=append_to_manifest, queue_max_frames=queue_max_frames)
    finally:
        awake.__exit__(None, None, None)


def _run_batch_loop(ctx, cfg, batch_id, ok_statuses, rows, t_batch, *, reviewed_snapshot, qc_report, max_reps,
                    qc_each_rep, qc_frames, pause_between_s, append_to_manifest, queue_max_frames):
    index = 0
    while max_reps is None or index < max_reps:
        plan = plan_next_acquisition(cfg.output_root, simulated=cfg.simulated,
                                     measurement_id=cfg.measurement_id,
                                     ground_truth_mm=cfg.ground_truth_mm)
        if plan.finished:
            print(f"{cfg.measurement_id} completa.", flush=True)
            break
        if plan.blocked:
            print(f"DETENIDO: {plan.session_path.name} existe con estado {plan.blocking_status}. "
                  f"Archívela con archive_session(...) y relance el lote.", flush=True)
            break
        index += 1
        rep_qc = qc_report
        qc_scope = "batch_start_shared"
        if qc_each_rep:
            rep_qc, _ = run_quality_check(ctx, n_frames=qc_frames, ground_truth_mm=cfg.ground_truth_mm,
                                          camera_snapshot=reviewed_snapshot)
            qc_scope = "per_repetition"
            if rep_qc.get("termination") == "interrupted_by_operator":
                print("DETENIDO: Interrupt durante el diagnóstico; no se adquirió la repetición.", flush=True)
                break
            if rep_qc.get("errors"):
                print(f"DETENIDO: el diagnóstico de rep_{plan.repetition:02d} reportó errores: "
                      f"{rep_qc['errors']}", flush=True)
                break
        rep_cfg = replace(cfg, repetition=plan.repetition, extra={
            **cfg.extra, "batch_id": batch_id, "batch_index": index, "qc_scope": qc_scope})
        if session_dir(rep_cfg) != plan.session_path:
            raise RuntimeError(f"Ruta inesperada: {session_dir(rep_cfg)} != {plan.session_path}")

        t0 = time.time()
        buffer = io.StringIO()
        try:
            with contextlib.redirect_stdout(buffer):
                report = run_acquisition(ctx, rep_cfg, reviewed_snapshot=reviewed_snapshot,
                                         qc_report={**rep_qc, "batch": {"batch_id": batch_id, "scope": qc_scope}},
                                         queue_max_frames=queue_max_frames, progress=None,
                                         append_to_manifest=append_to_manifest)
        except BaseException as exc:
            # Deja evidencia en la carpeta de la repetición (si llegó a crearse) y detiene el lote.
            text = (f"{utc_now_iso()} batch {batch_id} rep_{plan.repetition:02d}\n"
                    f"{traceback.format_exc()}\n--- salida capturada ---\n{buffer.getvalue()}")
            if plan.session_path.is_dir():
                try:
                    (plan.session_path / "batch_error.txt").write_text(text, encoding="utf-8")
                except OSError:
                    pass
            print(f"\nDETENIDO: rep_{plan.repetition:02d} falló con {type(exc).__name__}: {exc}\n"
                  f"Detalle en {plan.session_path / 'batch_error.txt'}", flush=True)
            if isinstance(exc, KeyboardInterrupt):
                print("(Interrupt del operador)", flush=True)
                break
            raise
        counts = report.get("counts", {})
        row = {"repetition": plan.repetition, "final_status": report.get("final_status"),
               "stored_frames": counts.get("stored_frames"),
               "estimated_missing_frames": counts.get("estimated_missing_frames"),
               "seconds": round(time.time() - t0, 1), "path": str(plan.session_path)}
        rows.append(row)
        print(f"  rep_{plan.repetition:02d}  {row['final_status']:<24s} frames {row['stored_frames']} "
              f"| faltantes {row['estimated_missing_frames']} | {row['seconds']:.1f} s", flush=True)
        if row["final_status"] not in ok_statuses:
            print("\nDETENIDO por estado no aceptado. Resumen de la sesión:\n", flush=True)
            print(format_summary(report), flush=True)
            break
        if pause_between_s > 0:
            time.sleep(pause_between_s)
    print(f"Lote terminado: {len(rows)} repeticiones en {time.time() - t_batch:.0f} s.", flush=True)
    return rows
