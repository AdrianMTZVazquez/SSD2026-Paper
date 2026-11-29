"""Protocolo experimental, validación de la configuración del operador y rutas.

Este módulo no se comunica con la cámara. Toda la lógica que decide *qué* se
adquiere y *dónde* se guarda vive aquí para poder probarse sin hardware.
"""

from __future__ import annotations

import math
import os
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

MAX_REFERENCE_DISTANCE_MM = 1800.0
SURFACE_DESCRIPTION = "single rigid matte white planar target"

# IP usada por los notebooks de adquisición existentes
# (Calibration/2.5_ValidationData_Acq.ipynb y 2.6_FrameCountDataset_Acq.ipynb).
# El repositorio no tiene un archivo de configuración central: se replica aquí
# como valor por defecto y se puede sobrescribir con IFM3D_IP o en el notebook.
REPOSITORY_CAMERA_IP = "169.254.246.5"
CAMERA_IP_ENV_VAR = "IFM3D_IP"

CAMPAIGN_DIRS = {
    "characterization": "characterization",
    "validation": "validation",
    "thermal": "thermal",
    "ambient": "ambient",
    "surface": "surface",
}


@dataclass(frozen=True)
class MeasurementSpec:
    """Una fila de las tablas del protocolo (Sección 3 de la especificación)."""

    measurement_id: str
    campaign: str
    nominal_distance_mm: float
    repetitions: int
    frames_per_repetition: int | None  # None => adquisición por duración
    duration_s: float | None  # None => adquisición por número de frames
    surface: str = SURFACE_DESCRIPTION


def _spec(mid, campaign, d, reps, frames=None, duration=None) -> MeasurementSpec:
    return MeasurementSpec(mid, campaign, float(d), reps, frames, duration)


PROTOCOL: dict[str, MeasurementSpec] = {
    s.measurement_id: s
    for s in (
        # A. Caracterización estadística: 5 x 3 x 3000 = 45 000 frames
        _spec("C01", "characterization", 500, 3, frames=3000),
        _spec("C02", "characterization", 800, 3, frames=3000),
        _spec("C03", "characterization", 1200, 3, frames=3000),
        _spec("C04", "characterization", 1500, 3, frames=3000),
        _spec("C05", "characterization", 1800, 3, frames=3000),
        # B. Validación independiente: 4 x 50 x 120 = 24 000 frames
        _spec("V01", "validation", 650, 50, frames=120),
        _spec("V02", "validation", 1000, 50, frames=120),
        _spec("V03", "validation", 1350, 50, frames=120),
        _spec("V04", "validation", 1700, 50, frames=120),
        # C. Estabilidad térmica: 60 min por duración
        _spec("T01", "thermal", 1200, 1, duration=3600.0),
        # T02: réplica de T01 a 1100 mm (máximo del setup actual), cámara fría, luz tenue.
        _spec("T02", "thermal", 1100, 1, duration=3600.0),
        # D. Luz ambiente a 1350 mm (ambas exposiciones en la ROI): 4 condiciones x 6 x 120.
        #    Se adquieren en orden ABCD-DCBA (3 + 3 repeticiones) para separar luz de deriva.
        #    De noche, persiana cerrada. Lo que importa es el infrarrojo cercano (~850 nm):
        #    L01 oscuro; L02 luces LED del cuarto (control: casi sin IR, debería igualar a L01);
        #    L03 lámpara incandescente/halógena lejos de la pared; L04 la misma lámpara cerca.
        _spec("L01", "ambient", 1350, 6, frames=120),
        _spec("L02", "ambient", 1350, 6, frames=120),
        _spec("L03", "ambient", 1350, 6, frames=120),
        _spec("L04", "ambient", 1350, 6, frames=120),
        # Setup fuera del laboratorio (máx. 1100 mm), 2026-11-29, tras T02 (cámara caliente):
        # L05 luz de día interior + luz del cuarto, ventana y puerta abiertas; L06 base (todo cerrado).
        _spec("L05", "ambient", 1100, 3, frames=120),
        _spec("L06", "ambient", 1100, 3, frames=120),
        # E. Superficie no vista por el modelo: tela pegada a la pared, misma luz que L06.
        MeasurementSpec("S01", "surface", 1100.0, 3, 120, None, surface="fabric on wall"),
        MeasurementSpec("S02", "surface", 700.0, 3, 120, None, surface="fabric on wall"),
    )
}


def measurement_dir_name(spec: MeasurementSpec) -> str:
    """``C01_0500mm``: ID + distancia nominal con 4 dígitos."""
    return f"{spec.measurement_id}_{int(round(spec.nominal_distance_mm)):04d}mm"


def repetition_dir_name(repetition: int) -> str:
    return f"rep_{int(repetition):02d}"


@dataclass
class AcquisitionConfig:
    """Configuración editable de UNA sesión (una repetición)."""

    output_root: Path
    campaign: str
    measurement_id: str
    ground_truth_mm: float
    repetition: int
    frame_count: int | None = None
    duration_s: float | None = None
    operator_notes: str = ""
    stabilization_delay_s: float = 0.0
    camera_ip_override: str | None = None
    ground_truth_method: str = "unspecified"
    ground_truth_uncertainty_mm: float | None = None
    # Tolerancia entre el GT medido y la distancia nominal del protocolo.
    ground_truth_tolerance_mm: float = 50.0
    # Desviaciones explícitas del protocolo (quedan registradas en metadata).
    allow_protocol_deviation: bool = False
    simulated: bool = False
    extra: dict[str, Any] = field(default_factory=dict)

    @property
    def spec(self) -> MeasurementSpec:
        return PROTOCOL[self.measurement_id]

    @property
    def acquisition_mode(self) -> str:
        return "duration" if self.duration_s is not None else "frames"

    def to_dict(self) -> dict[str, Any]:
        out = asdict(self)
        out["output_root"] = str(self.output_root)
        out["acquisition_mode"] = self.acquisition_mode
        return out


class ConfigurationError(ValueError):
    """La configuración solicitada no corresponde al protocolo."""


def _finite_positive(name: str, value: Any) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise ConfigurationError(f"{name} debe ser numérico (recibido {value!r}).") from exc
    if not math.isfinite(number) or number <= 0:
        raise ConfigurationError(f"{name} debe ser finito y > 0 (recibido {value!r}).")
    return number


def validate_config(cfg: AcquisitionConfig) -> list[str]:
    """Valida la configuración y devuelve advertencias no bloqueantes.

    Lanza ``ConfigurationError`` ante cualquier violación del protocolo que no
    haya sido autorizada con ``allow_protocol_deviation=True``.
    """
    warnings: list[str] = []
    if cfg.campaign not in CAMPAIGN_DIRS:
        raise ConfigurationError(
            f"Campaña desconocida {cfg.campaign!r}. Opciones: {sorted(CAMPAIGN_DIRS)}."
        )
    if cfg.measurement_id not in PROTOCOL:
        raise ConfigurationError(
            f"Measurement ID desconocido {cfg.measurement_id!r}. "
            f"Opciones: {sorted(PROTOCOL)}."
        )
    spec = cfg.spec
    if spec.campaign != cfg.campaign:
        raise ConfigurationError(
            f"{cfg.measurement_id} pertenece a la campaña {spec.campaign!r}, "
            f"no a {cfg.campaign!r}."
        )

    gt = _finite_positive("ground_truth_mm", cfg.ground_truth_mm)
    if gt > MAX_REFERENCE_DISTANCE_MM:
        raise ConfigurationError(
            f"ground_truth_mm={gt:g} supera el máximo de la campaña "
            f"({MAX_REFERENCE_DISTANCE_MM:g} mm)."
        )
    deviation = abs(gt - spec.nominal_distance_mm)
    if deviation > cfg.ground_truth_tolerance_mm:
        msg = (
            f"ground_truth_mm={gt:g} se aleja {deviation:.1f} mm de la distancia "
            f"nominal de {cfg.measurement_id} ({spec.nominal_distance_mm:g} mm; "
            f"tolerancia {cfg.ground_truth_tolerance_mm:g} mm)."
        )
        if not cfg.allow_protocol_deviation:
            raise ConfigurationError(msg)
        warnings.append("DESVIACIÓN AUTORIZADA: " + msg)

    if not isinstance(cfg.repetition, int) or isinstance(cfg.repetition, bool):
        raise ConfigurationError("repetition debe ser un entero.")
    if not 1 <= cfg.repetition <= spec.repetitions:
        raise ConfigurationError(
            f"repetition={cfg.repetition} fuera de rango para {cfg.measurement_id} "
            f"(1..{spec.repetitions})."
        )

    if (cfg.frame_count is None) == (cfg.duration_s is None):
        raise ConfigurationError("Defina exactamente uno: frame_count o duration_s.")
    if spec.duration_s is not None:  # campaña térmica
        if cfg.duration_s is None:
            raise ConfigurationError(
                f"{cfg.measurement_id} se adquiere por duración; defina duration_s."
            )
        duration = _finite_positive("duration_s", cfg.duration_s)
        if duration != spec.duration_s:
            msg = f"duration_s={duration:g} s difiere del protocolo ({spec.duration_s:g} s)."
            if not cfg.allow_protocol_deviation:
                raise ConfigurationError(msg)
            warnings.append("DESVIACIÓN AUTORIZADA: " + msg)
    else:
        if cfg.frame_count is None:
            raise ConfigurationError(
                f"{cfg.measurement_id} se adquiere por número de frames; defina frame_count."
            )
        if not isinstance(cfg.frame_count, int) or cfg.frame_count < 1:
            raise ConfigurationError("frame_count debe ser un entero >= 1.")
        if cfg.frame_count != spec.frames_per_repetition:
            msg = (
                f"frame_count={cfg.frame_count} difiere del protocolo "
                f"({spec.frames_per_repetition})."
            )
            if not cfg.allow_protocol_deviation:
                raise ConfigurationError(msg)
            warnings.append("DESVIACIÓN AUTORIZADA: " + msg)

    if cfg.stabilization_delay_s < 0 or not math.isfinite(cfg.stabilization_delay_s):
        raise ConfigurationError("stabilization_delay_s debe ser finito y >= 0.")
    if cfg.ground_truth_uncertainty_mm is not None:
        _finite_positive("ground_truth_uncertainty_mm", cfg.ground_truth_uncertainty_mm)
    if cfg.camera_ip_override is not None and not re.fullmatch(
        r"\d{1,3}(\.\d{1,3}){3}", str(cfg.camera_ip_override)
    ):
        raise ConfigurationError(f"IP no válida: {cfg.camera_ip_override!r}.")
    return warnings


def resolve_camera_ip(override: str | None = None) -> tuple[str, str]:
    """Devuelve ``(ip, fuente)`` con prioridad override > entorno > repositorio."""
    if override:
        return str(override), "notebook override"
    env_ip = os.environ.get(CAMERA_IP_ENV_VAR)
    if env_ip:
        return env_ip, f"environment variable {CAMERA_IP_ENV_VAR}"
    return REPOSITORY_CAMERA_IP, "repository default (Calibration acquisition notebooks)"


def session_dir(cfg: AcquisitionConfig) -> Path:
    """``<root>/raw/<campaña>/<ID>_<dist>mm/rep_XX`` (``simulated`` si es simulada).

    Los datos simulados NUNCA se escriben bajo ``raw/``.
    """
    top = "simulated" if cfg.simulated else "raw"
    return (
        Path(cfg.output_root)
        / top
        / CAMPAIGN_DIRS[cfg.campaign]
        / measurement_dir_name(cfg.spec)
        / repetition_dir_name(cfg.repetition)
    )


def campaign_manifest_path(cfg: AcquisitionConfig) -> Path:
    top = "simulated" if cfg.simulated else "raw"
    return Path(cfg.output_root) / top / "campaign_manifest.csv"


def protocol_table() -> list[dict[str, Any]]:
    """Tabla del protocolo para mostrar en el notebook."""
    rows = []
    for spec in PROTOCOL.values():
        rows.append(
            {
                "measurement_id": spec.measurement_id,
                "campaign": spec.campaign,
                "nominal_distance_mm": spec.nominal_distance_mm,
                "repetitions": spec.repetitions,
                "frames_per_repetition": spec.frames_per_repetition,
                "duration_s": spec.duration_s,
                "directory": measurement_dir_name(spec),
            }
        )
    return rows
