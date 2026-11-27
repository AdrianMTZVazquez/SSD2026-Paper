"""Detección automática de la siguiente toma pendiente del protocolo.

Sólo lee archivos (``metadata.json`` de cada sesión); nunca escribe ni se
comunica con la cámara. La fuente de verdad es lo que hay en disco, no el
manifiesto CSV.

Reglas
------
* Se recorre ``PROTOCOL`` en orden (C01..C05, V01..V04, T01) y, dentro de cada
  medición, ``rep_01..rep_NN``.
* Un hueco está *hecho* si su carpeta ``rep_XX`` existe y su ``final_status``
  está en ``DONE_STATUSES``.
* Un hueco con carpeta pero sin estado aceptable (INCOMPLETE, INTEGRITY_FAILED,
  sin metadata...) *bloquea*: la adquisición nunca sobrescribe, así que hay que
  archivarlo (``archive_session``) y volver a tomarlo.
* La siguiente toma es el primer hueco no hecho.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .config import (
    CAMPAIGN_DIRS, PROTOCOL, MeasurementSpec, measurement_dir_name, repetition_dir_name,
)

DONE_STATUSES = frozenset({"SUCCESS", "COMPLETED_WITH_ANOMALIES"})


def _data_top(output_root: Path, simulated: bool) -> Path:
    return Path(output_root) / ("simulated" if simulated else "raw")


def measurement_path(output_root: Path, spec: MeasurementSpec, simulated: bool = False) -> Path:
    return _data_top(output_root, simulated) / CAMPAIGN_DIRS[spec.campaign] / measurement_dir_name(spec)


def read_session_metadata(session: Path) -> dict[str, Any] | None:
    try:
        with (Path(session) / "metadata.json").open(encoding="utf-8") as stream:
            return json.load(stream)
    except (OSError, ValueError):
        return None


def session_status(session: Path) -> str:
    """``final_status`` de la sesión, ``IN_PROGRESS_OR_CRASHED`` o ``NO_METADATA``."""
    meta = read_session_metadata(session)
    if meta is None:
        return "NO_METADATA"
    return str(meta.get("final_status") or "IN_PROGRESS_OR_CRASHED")


@dataclass
class Slot:
    spec: MeasurementSpec
    repetition: int
    path: Path
    status: str | None  # None = carpeta inexistente

    @property
    def done(self) -> bool:
        return self.status in DONE_STATUSES

    @property
    def blocking(self) -> bool:
        return self.status is not None and not self.done


def campaign_slots(output_root: Path, simulated: bool = False) -> list[Slot]:
    slots = []
    for spec in PROTOCOL.values():
        base = measurement_path(output_root, spec, simulated)
        for rep in range(1, spec.repetitions + 1):
            path = base / repetition_dir_name(rep)
            slots.append(Slot(spec, rep, path, session_status(path) if path.is_dir() else None))
    return slots


def progress_table(output_root: Path, simulated: bool = False) -> list[dict[str, Any]]:
    """Una fila por medición: repeticiones hechas / totales y huecos bloqueados."""
    rows: dict[str, dict[str, Any]] = {}
    for s in campaign_slots(output_root, simulated):
        row = rows.setdefault(s.spec.measurement_id, {
            "measurement_id": s.spec.measurement_id, "campaign": s.spec.campaign,
            "nominal_distance_mm": s.spec.nominal_distance_mm, "done": 0,
            "total": s.spec.repetitions, "blocked": []})
        row["done"] += s.done
        if s.blocking:
            row["blocked"].append(f"rep_{s.repetition:02d}:{s.status}")
    return list(rows.values())


@dataclass
class AcquisitionPlan:
    spec: MeasurementSpec | None
    repetition: int | None
    session_path: Path | None
    ground_truth_mm: float | None
    ground_truth_source: str
    blocking_status: str | None = None
    last_session: dict[str, Any] | None = None
    move_target: bool = False
    notes: list[str] = field(default_factory=list)

    @property
    def finished(self) -> bool:
        return self.spec is None

    @property
    def blocked(self) -> bool:
        return self.blocking_status is not None

    def raise_if_not_ready(self) -> None:
        if self.finished:
            raise RuntimeError("No quedan tomas pendientes en el protocolo (o en la medición forzada).")
        if self.blocked:
            raise RuntimeError(
                f"{self.session_path} existe con estado {self.blocking_status}. Archívela con "
                f"archive_session(Path(r'{self.session_path}'), 'motivo') y vuelva a ejecutar la celda.")


def _last_acquired(slots: list[Slot]) -> dict[str, Any] | None:
    best = None
    for s in slots:
        if not s.done:
            continue
        meta = read_session_metadata(s.path) or {}
        end = meta.get("end_utc") or ""
        if best is None or end > best["end_utc"]:
            req = meta.get("request", {})
            best = {"measurement_id": s.spec.measurement_id, "repetition": s.repetition,
                    "path": s.path, "end_utc": end,
                    "ground_truth_mm": req.get("ground_truth_mm"),
                    "ground_truth_method": req.get("ground_truth_method")}
    return best


def plan_next_acquisition(output_root: Path, *, simulated: bool = False,
                          measurement_id: str | None = None,
                          ground_truth_mm: float | None = None) -> AcquisitionPlan:
    """Siguiente hueco pendiente (opcionalmente restringido a ``measurement_id``).

    GT por defecto: el de la última toma si es la misma medición (el objetivo no
    se movió); si no, la distancia nominal del protocolo.
    """
    if measurement_id is not None and measurement_id not in PROTOCOL:
        raise ValueError(f"Measurement ID desconocido {measurement_id!r}. Opciones: {sorted(PROTOCOL)}.")
    slots = campaign_slots(output_root, simulated)
    last = _last_acquired(slots)
    candidates = [s for s in slots if measurement_id is None or s.spec.measurement_id == measurement_id]
    slot = next((s for s in candidates if not s.done), None)
    if slot is None:
        return AcquisitionPlan(None, None, None, None, "n/a", last_session=last)

    same_position = last is not None and last["measurement_id"] == slot.spec.measurement_id
    if ground_truth_mm is not None:
        gt, source = float(ground_truth_mm), "notebook (manual)"
    elif same_position and last.get("ground_truth_mm") is not None:
        gt, source = float(last["ground_truth_mm"]), f"toma anterior ({last['path'].name})"
    else:
        gt, source = slot.spec.nominal_distance_mm, "nominal del protocolo (MÍDALO y ajústelo si difiere)"

    plan = AcquisitionPlan(slot.spec, slot.repetition, slot.path, gt, source,
                           blocking_status=slot.status if slot.blocking else None,
                           last_session=last, move_target=not same_position)
    skipped = [s for s in candidates if s.blocking and s is not slot]
    if skipped:
        plan.notes.append("Otros huecos bloqueados: " + ", ".join(
            f"{s.spec.measurement_id} rep_{s.repetition:02d} ({s.status})" for s in skipped))
    return plan


def format_plan(plan: AcquisitionPlan) -> str:
    lines = []
    if plan.last_session:
        ls = plan.last_session
        lines.append(f"Última toma válida : {ls['measurement_id']} rep_{ls['repetition']:02d} "
                     f"(GT {ls['ground_truth_mm']} mm, fin {ls['end_utc'][:19]} UTC)")
    else:
        lines.append("Última toma válida : ninguna")
    if plan.finished:
        lines.append("SIGUIENTE TOMA     : ninguna — protocolo completo.")
        return "\n".join(lines)
    s = plan.spec
    mode = (f"{s.frames_per_repetition} frames" if s.duration_s is None else f"{s.duration_s:g} s")
    lines.append(f"SIGUIENTE TOMA     : {s.measurement_id} rep_{plan.repetition:02d} de {s.repetitions} "
                 f"| {s.campaign} | nominal {s.nominal_distance_mm:g} mm | {mode}")
    lines.append(f"GT                 : {plan.ground_truth_mm:g} mm  <- {plan.ground_truth_source}")
    lines.append(f"Ruta               : {plan.session_path}")
    if plan.move_target:
        lines.append(f">>> CAMBIO DE POSICIÓN: coloque el objetivo a {s.nominal_distance_mm:g} mm "
                     f"y mida el GT antes de adquirir.")
    if plan.blocked:
        lines.append(f">>> BLOQUEADA: la carpeta ya existe con estado {plan.blocking_status}. "
                     f"Use archive_session(...) para apartarla y re-ejecute.")
    lines.extend("nota: " + n for n in plan.notes)
    return "\n".join(lines)


def archive_session(session: Path, reason: str) -> Path:
    """Renombra una sesión fallida a ``rep_XX_<motivo>`` (no borra nada)."""
    session = Path(session)
    if not session.is_dir():
        raise FileNotFoundError(session)
    if session_status(session) in DONE_STATUSES:
        raise ValueError(f"{session} es una sesión válida ({session_status(session)}); no se archiva.")
    slug = re.sub(r"[^A-Za-z0-9]+", "_", reason.strip()).strip("_").lower() or "archivada"
    target = session.with_name(f"{session.name}_{slug}")
    if target.exists():
        raise FileExistsError(target)
    session.rename(target)
    return target
