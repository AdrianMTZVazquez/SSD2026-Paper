"""Acceso a la O3D303 vía ifm3dpy: conexión, versiones, configuración y frames.

Hechos verificados en el código fuente de ifm3d v1.7.0
(ProyectoTesis/ifm3d, modules/framegrabber y modules/device):

* ``FrameGrabber`` activa *masking* por defecto para O3D. Con masking, el SDK
  pone a 0 en el host los píxeles con bit 0 de confianza activo. Aquí se
  desactiva SIEMPRE antes de ``start`` y se registra ``is_masking()``.
* ``Frame.timestamps()``: con encabezado de chunk v>1 devuelve
  ``[t_sensor, t_sensor + offset]`` (reloj de la cámara). Con encabezado v1
  devuelve UNA sola entrada que es ``system_clock::now()`` del HOST. El número
  de entradas es la única forma de distinguirlos desde Python.
* pybind11/chrono convierte el ``time_point`` a ``datetime`` *naive* en hora
  local; ``datetime.timestamp()`` hace la conversión inversa con la misma zona.
* ``Frame.frame_count()`` es el contador del chunk del sensor: sus saltos son la
  evidencia de frames perdidos (no el jitter de los timestamps del host).
* ``Device.to_json()`` envuelve la lectura en una sesión de edición XML-RPC
  (solo lectura, no guarda). En la O3D interrumpe el stream: llamarla sólo con
  el FrameGrabber detenido.
* ``FrameGrabber.start`` envía el esquema PCIC con el comando ``c`` (por
  conexión); no modifica la configuración persistente de la cámara.
* ``EXPOSURE_TIME``: 12 bytes = 3 x uint32 (``exposure_time_1..3``).
  ``ILLUMINATION_TEMP``: 4 bytes = float32 (``temp_illu``).
"""

from __future__ import annotations

import hashlib
import importlib
import json
import platform
import re
import socket
import sys
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np

SENSOR_WIDTH = 352
SENSOR_HEIGHT = 264

# Mapa de bits de CONFIDENCE_IMAGE (ProyectoTesis/ifm3d/doc/O3D_confidence.md).
# Coincide con notebook_utils.BIT_* del proyecto Calibration (bits 0,1,2,3,6),
# y añade los bits documentados 4-5 (exposición) y 7 (píxel sospechoso).
BIT_INVALID = 0
BIT_SATURATED = 1
BIT_BAD_AB_SYM = 2
BIT_LOW_AMPLITUDE = 3
BITS_EXPOSURE_INDICATOR = (4, 5)
BIT_CLIPPED = 6
BIT_SUSPECT = 7

CONFIDENCE_BIT_DOC = {
    "0": "pixel invalid (only bit needed for validity); firmware sets distance and XYZ to 0",
    "1": "pixel saturated (contributes to invalid)",
    "2": "bad A-B symmetry (contributes to invalid)",
    "3": "amplitude below minimum amplitude threshold (contributes to invalid)",
    "5:4": (
        "exposure time indicator: 00 unused; 01 shortest (3-exposure mode only); "
        "10 middle (3-exposure) / short (2-exposure); 11 longest (always in single exposure)"
    ),
    "6": "clipped by 3D clipping box (contributes to invalid)",
    "7": "suspect/defective pixel; value replaced by interpolation (does not contribute to invalid)",
    "source": "ifm3d v1.7.0 doc/O3D_confidence.md",
}
EXPOSURE_INDICATOR_LABELS = {0: "unused", 1: "shortest", 2: "middle_or_short", 3: "longest"}


@dataclass(frozen=True)
class ChannelSpec:
    """Canal solicitado al SDK y cómo almacenarlo."""

    name: str  # nombre del dataset en frames.h5
    buffer_name: str  # nombre en ifm3dpy.framegrabber.buffer_id
    kind: str  # "image" (H, W) | "exposure" (3,) | "temperature" ()
    unit: str
    description: str


CHANNELS: tuple[ChannelSpec, ...] = (
    ChannelSpec(
        "z", "CARTESIAN_Z_COMPONENT", "image", "mm (int16 native)",
        "Axial depth Z from the sensor's Cartesian output (z_image). Same component "
        "used as depth by the Calibration project (xyz[..., 2]). 0 where firmware invalidates.",
    ),
    ChannelSpec("x", "CARTESIAN_X_COMPONENT", "image", "mm (int16 native)", "Cartesian X (x_image)."),
    ChannelSpec("y", "CARTESIAN_Y_COMPONENT", "image", "mm (int16 native)", "Cartesian Y (y_image)."),
    ChannelSpec(
        "radial_distance", "RADIAL_DISTANCE_IMAGE", "image", "mm (uint16 native)",
        "Radial distance along the pixel ray (distance_image). 0 where firmware invalidates.",
    ),
    ChannelSpec(
        "amplitude", "AMPLITUDE_IMAGE", "image", "arbitrary sensor units",
        "Amplitude as reported by the sensor (amplitude_image). Not equivalent to raw optical intensity.",
    ),
    ChannelSpec(
        "norm_amplitude", "NORM_AMPLITUDE_IMAGE", "image", "arbitrary sensor units",
        "Exposure-normalized amplitude (normalized_amplitude_image). Not raw optical intensity.",
    ),
    ChannelSpec(
        "confidence", "CONFIDENCE_IMAGE", "image", "bit field",
        "Complete per-pixel confidence/status bits; see attribute confidence_bits.",
    ),
    ChannelSpec(
        "exposure_times_us", "EXPOSURE_TIME", "exposure", "microseconds",
        "exposure_time_1..3 decoded from 12 raw bytes as little-endian uint32; unused slots are 0.",
    ),
    ChannelSpec(
        "illumination_temp_c", "ILLUMINATION_TEMP", "temperature", "degC",
        "Illumination temperature decoded from 4 raw bytes as little-endian float32.",
    ),
)
CHANNEL_NAMES = tuple(c.name for c in CHANNELS)

# Buffers estáticos de calibración: se capturan una vez por sesión, no por frame.
CALIBRATION_BUFFERS = (
    "INTRINSIC_CALIB",
    "INVERSE_INTRINSIC_CALIBRATION",
    "EXTRINSIC_CALIB",
    "UNIT_VECTOR_ALL",
)

DEFAULT_START_TIMEOUT_MS = 5000


class CameraError(RuntimeError):
    """Error de comunicación o de formato con la cámara."""


# ---------------------------------------------------------------------------
# Backend: ifm3dpy real o el simulador (misma interfaz mínima)
# ---------------------------------------------------------------------------
@dataclass
class Backend:
    Device: Callable[..., Any]
    FrameGrabber: Callable[..., Any]
    buffer_id: Any
    version: str
    simulated: bool


def load_backend(simulated: bool = False) -> Backend:
    """Importa ifm3dpy (o el simulador). Falla con un mensaje explícito."""
    if simulated:
        from . import simulation

        return Backend(
            simulation.SimulatedDevice,
            simulation.SimulatedFrameGrabber,
            simulation.buffer_id,
            simulation.SIMULATOR_VERSION,
            True,
        )
    try:
        ifm3dpy = importlib.import_module("ifm3dpy")
        from ifm3dpy.device import Device  # type: ignore
        from ifm3dpy.framegrabber import FrameGrabber, buffer_id  # type: ignore
    except ImportError as exc:
        raise CameraError(
            "No se pudo importar ifm3dpy. Use el kernel/entorno de adquisición "
            "(conda 'PHD' o la imagen Docker con INSTALL_IFM3D=true)."
        ) from exc
    return Backend(Device, FrameGrabber, buffer_id, str(ifm3dpy.__version__), False)


def resolve_buffer_ids(backend: Backend, names: Sequence[str]) -> dict[str, Any]:
    """Traduce nombres a ``buffer_id``; los que la versión no expone se omiten."""
    out = {}
    for name in names:
        bid = getattr(backend.buffer_id, name, None)
        if bid is not None:
            out[name] = bid
    return out


def channel_buffer_ids(backend: Backend) -> dict[str, Any]:
    """``{nombre_canal: buffer_id}`` para los canales que existen en el SDK."""
    ids = resolve_buffer_ids(backend, [c.buffer_name for c in CHANNELS])
    return {c.name: ids[c.buffer_name] for c in CHANNELS if c.buffer_name in ids}


# ---------------------------------------------------------------------------
# Conexión e información del sensor
# ---------------------------------------------------------------------------
def connect(backend: Backend, ip: str) -> Any:
    try:
        device = backend.Device(ip)
    except Exception as exc:  # el SDK lanza RuntimeError/ifm3dpy.Error
        raise CameraError(f"No se pudo crear Device({ip!r}): {exc}") from exc
    return device


def _call(fn: Callable[[], Any]) -> Any:
    """Llama a un accesor y devuelve el valor o ``{'unavailable': motivo}``."""
    try:
        return fn()
    except Exception as exc:
        return {"unavailable": f"{type(exc).__name__}: {exc}"}


def device_info(device: Any) -> dict[str, Any]:
    """Identificadores accesibles SIN sesión de edición (no interrumpe stream)."""
    info: dict[str, Any] = {}
    info["device_type"] = _call(lambda: str(device.device_type()))
    info["device_family"] = _call(lambda: str(device.who_am_i()))
    info["firmware_version"] = _call(lambda: str(device.firmware_version()))
    info["ip"] = _call(lambda: str(device.ip))
    for key in ("ArticleNumber", "ArticleStatus", "Name", "PcicTcpPort", "PcicProtocolVersion"):
        info[key] = _call(lambda key=key: device.device_parameter(key))
    return info


def software_versions(backend: Backend) -> dict[str, Any]:
    versions: dict[str, Any] = {
        "python": sys.version,
        "platform": platform.platform(),
        "hostname": socket.gethostname(),
        "ifm3dpy": backend.version,
        "backend_simulated": backend.simulated,
        "numpy": np.__version__,
        "timezone": time.tzname,
        "utc_offset_s": datetime.now().astimezone().utcoffset().total_seconds(),
    }
    for mod in ("h5py", "pandas", "matplotlib"):
        try:
            versions[mod] = importlib.import_module(mod).__version__
        except Exception as exc:
            versions[mod] = f"unavailable ({type(exc).__name__})"
    try:
        import h5py

        versions["hdf5"] = h5py.version.hdf5_version
    except Exception:
        versions["hdf5"] = "unavailable"
    versions["itof_acquisition_sources_sha256"] = source_hashes()
    return versions


def source_hashes() -> dict[str, str]:
    """SHA-256 de cada módulo de este paquete (trazabilidad del código usado)."""
    here = Path(__file__).resolve().parent
    return {
        p.name: hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(here.glob("*.py"))
    }


# ---------------------------------------------------------------------------
# Snapshot de configuración (solo lectura)
# ---------------------------------------------------------------------------
def read_camera_config(device: Any, grabber: Any | None = None) -> dict[str, Any]:
    """``to_json()`` sin modificaciones. Exige el stream detenido."""
    if grabber is not None and grabber.is_running():
        raise CameraError(
            "to_json() abre una sesión de edición e interrumpe el stream; "
            "detenga el FrameGrabber antes de leer la configuración."
        )
    try:
        return device.to_json()
    except Exception as exc:
        raise CameraError(f"device.to_json() falló: {exc}") from exc


def _get(mapping: Any, *path: str) -> Any:
    node = mapping
    for key in path:
        if not isinstance(node, Mapping) or key not in node:
            return "unavailable"
        node = node[key]
    return node


def _find_keys(node: Any, predicate: Callable[[str], bool], prefix: str = "") -> dict[str, Any]:
    found: dict[str, Any] = {}
    if isinstance(node, Mapping):
        for key, value in node.items():
            path = f"{prefix}/{key}" if prefix else str(key)
            if predicate(str(key)) and not isinstance(value, (Mapping, list)):
                found[path] = value
            found.update(_find_keys(value, predicate, path))
    elif isinstance(node, list):
        for i, value in enumerate(node):
            found.update(_find_keys(value, predicate, f"{prefix}[{i}]"))
    return found


IMAGER_KEYS_OF_INTEREST = (
    "Type", "ExposureTime", "ExposureTimeRatio", "ExposureTimeList", "FrameRate",
    "MinimumAmplitude", "SymmetryThreshold", "SpatialFilterType", "TemporalFilterType",
    "SpatialFilter", "TemporalFilter", "ContinuousAutoExposure", "ReduceMotionArtifacts",
    "EnableAmplitudeCorrection", "EnableFastFrequency", "EnableFilterAmplitudeImage",
    "EnableFilterDistanceImage", "EnableRectificationAmplitudeImage",
    "EnableRectificationDistanceImage", "Channel", "ClippingLeft", "ClippingRight",
    "ClippingTop", "ClippingBottom", "ClippingCuboid", "MaxAllowedLEDFrameRate",
    "TwoFreqMaxLineDistPercentage", "ThreeFreqMax2FLineDistPercentage",
    "ThreeFreqMax3FLineDistPercentage",
)


def summarize_camera_config(cfg_json: Mapping[str, Any]) -> dict[str, Any]:
    """Extrae los campos relevantes SIN inventar: lo ausente es 'unavailable'.

    La representación original completa se guarda aparte en camera_config.json.
    """
    root = cfg_json.get("ifm3d", cfg_json) if isinstance(cfg_json, Mapping) else {}
    device = _get(root, "Device")
    active = _get(device, "ActiveApplication")
    apps = root.get("Apps", []) if isinstance(root, Mapping) else []
    active_app: Any = "unavailable"
    if isinstance(apps, list):
        for app in apps:
            if isinstance(app, Mapping) and str(app.get("Index")) == str(active):
                active_app = app
                break
    imager = _get(active_app, "Imager") if isinstance(active_app, Mapping) else "unavailable"
    summary = {
        "library_info": _get(root, "_"),
        "device_name": _get(device, "Name"),
        "article_number": _get(device, "ArticleNumber"),
        "article_status": _get(device, "ArticleStatus"),
        "active_application_index": active,
        "active_application_name": _get(active_app, "Name") if active_app != "unavailable" else "unavailable",
        "active_application_id": _get(active_app, "Id") if active_app != "unavailable" else "unavailable",
        "trigger_mode": _get(active_app, "TriggerMode") if active_app != "unavailable" else "unavailable",
        "imager": {
            key: (_get(imager, key) if isinstance(imager, Mapping) else "unavailable")
            for key in IMAGER_KEYS_OF_INTEREST
        },
        "imager_full": imager,
        # "temp" sin "temporal"/"template" (TemporalFilterType, TemplateInfo no son temperaturas)
        "temperatures": _find_keys(root, lambda k: re.match(r".*temp(?!oral|late)", k.lower()) is not None),
        "time": _get(root, "Time"),
        "sw_version": _get(root, "_", "SWVersion"),
        "hw_info": _get(root, "_", "HWInfo"),
    }
    if not summary["temperatures"]:
        summary["temperatures"] = "unavailable"
    else:
        # O3D303 fw 1.71: TemperatureFront1/2 = 3276.7 (0x7FFF / 10), centinela de
        # sensor no disponible. Se conserva el valor original y sólo se anota.
        notes = {}
        for key, value in summary["temperatures"].items():
            try:
                if float(value) >= 3276.0:
                    notes[key] = "probable sentinel 0x7FFF/10 (sensor not available); not a temperature"
            except (TypeError, ValueError):
                pass
        summary["temperature_notes"] = notes
    summary["image_timestamp_reference"] = _get(device, "ImageTimestampReference")
    return summary


def config_fingerprint(cfg_json: Mapping[str, Any]) -> str:
    """Hash de la configuración sin campos volátiles (fecha, temperaturas, hora)."""
    volatile = ("date", "temp", "time", "uptime", "operatinghours", "boot")

    def strip(node: Any) -> Any:
        if isinstance(node, Mapping):
            return {
                k: strip(v)
                for k, v in sorted(node.items())
                if not any(word in str(k).lower() for word in volatile)
            }
        if isinstance(node, list):
            return [strip(v) for v in node]
        return node

    payload = json.dumps(strip(cfg_json), sort_keys=True, default=str).encode()
    return hashlib.sha256(payload).hexdigest()


# ---------------------------------------------------------------------------
# FrameGrabber
# ---------------------------------------------------------------------------
def make_grabber(backend: Backend, device: Any) -> tuple[Any, dict[str, Any]]:
    """Crea un FrameGrabber con masking DESACTIVADO y devuelve su estado."""
    grabber = backend.FrameGrabber(device)
    default_masking = _call(lambda: bool(grabber.is_masking()))
    grabber.set_masking(False)
    masking_now = bool(grabber.is_masking())
    if masking_now:
        raise CameraError("No fue posible desactivar el masking del FrameGrabber.")
    return grabber, {"masking_default": default_masking, "masking_active": masking_now}


def start_grabber(grabber: Any, buffers: Sequence[Any], timeout_ms: int = DEFAULT_START_TIMEOUT_MS) -> None:
    if grabber.is_running():
        raise CameraError("El FrameGrabber ya estaba activo.")
    ready = grabber.start(list(buffers)).wait_for(timeout_ms)
    if ready is False:
        stop_grabber(grabber, timeout_ms)
        raise CameraError(f"El FrameGrabber no inició en {timeout_ms} ms.")


def stop_grabber(grabber: Any, timeout_ms: int = DEFAULT_START_TIMEOUT_MS) -> None:
    if grabber.is_running():
        stopped = grabber.stop().wait_for(timeout_ms)
        if stopped is False:
            raise CameraError(f"El FrameGrabber no se detuvo en {timeout_ms} ms.")


# ---------------------------------------------------------------------------
# Extracción de un frame (se ejecuta en el hilo de E/S del SDK: debe ser rápida)
# ---------------------------------------------------------------------------
def _datetime_to_us(dt: Any) -> int:
    return int(round(dt.timestamp() * 1_000_000))


def decode_exposure(raw: np.ndarray) -> np.ndarray:
    data = np.ascontiguousarray(raw).view(np.uint8).ravel()
    if data.size != 12:
        raise CameraError(f"EXPOSURE_TIME con {data.size} bytes (se esperaban 12).")
    return data.view("<u4").astype(np.uint32)


def decode_temperature(raw: np.ndarray) -> np.float32:
    data = np.ascontiguousarray(raw).view(np.uint8).ravel()
    if data.size != 4:
        raise CameraError(f"ILLUMINATION_TEMP con {data.size} bytes (se esperaban 4).")
    return np.float32(data.view("<f4")[0])


def extract_frame(frame: Any, channel_ids: Mapping[str, Any]) -> dict[str, Any]:
    """Copia los buffers de un ``Frame`` a numpy, sin alterar sus valores.

    Devuelve ``{"channels": {...}, "missing": [...], "sensor_frame_count",
    "sensor_timestamps_us": [...]}``. Un canal ausente se reporta en
    ``missing``; nunca se rellena con un valor inventado.
    """
    kinds = {c.name: c.kind for c in CHANNELS}
    channels: dict[str, Any] = {}
    missing: list[str] = []
    for name, bid in channel_ids.items():
        if not frame.has_buffer(bid):
            missing.append(name)
            continue
        arr = np.array(frame.get_buffer(bid), copy=True)
        if kinds[name] == "exposure":
            arr = decode_exposure(arr)
        elif kinds[name] == "temperature":
            arr = decode_temperature(arr)
        elif arr.ndim == 3 and arr.shape[-1] == 1:
            arr = arr[..., 0]
        channels[name] = arr
    stamps = [_datetime_to_us(ts) for ts in frame.timestamps()]
    return {
        "channels": channels,
        "missing": missing,
        "sensor_frame_count": int(frame.frame_count()),
        "sensor_timestamps_us": stamps,
    }


def timestamp_source(n_entries: int) -> str:
    """Interpretación de ``len(frame.timestamps())`` según ifm3d v1.7.0."""
    if n_entries >= 2:
        return "sensor_clock"
    if n_entries == 1:
        return "host_clock_fallback_chunk_header_v1"
    return "unavailable"


def capture_calibration_buffers(
    backend: Backend, device: Any, timeout_ms: int = 3000
) -> dict[str, Any]:
    """Captura un frame con los buffers estáticos de calibración (no se guarda
    como dato científico; sólo los parámetros). Abre y cierra su propio stream."""
    ids = resolve_buffer_ids(backend, CALIBRATION_BUFFERS)
    result: dict[str, Any] = {"requested": list(ids), "arrays": {}, "missing": []}
    if not ids:
        result["error"] = "ningún buffer de calibración disponible en esta versión del SDK"
        return result
    grabber, masking = make_grabber(backend, device)
    result["grabber"] = masking
    try:
        start_grabber(grabber, list(ids.values()))
        ok, frame = grabber.wait_for_frame().wait_for(timeout_ms)
        if not ok:
            result["error"] = f"sin frame en {timeout_ms} ms"
            return result
        for name, bid in ids.items():
            if frame.has_buffer(bid):
                result["arrays"][name] = np.array(frame.get_buffer(bid), copy=True)
            else:
                result["missing"].append(name)
    except Exception as exc:
        result["error"] = f"{type(exc).__name__}: {exc}"
    finally:
        stop_grabber(grabber)
    return result


# ---------------------------------------------------------------------------
# Decodificación de confianza (para diagnóstico y verificación; nunca se
# usa para modificar los datos guardados)
# ---------------------------------------------------------------------------
def bit_mask(confidence: np.ndarray, bit: int) -> np.ndarray:
    return ((np.asarray(confidence).astype(np.uint32) >> bit) & 1).astype(bool)


def exposure_indicator(confidence: np.ndarray) -> np.ndarray:
    """Valor 0..3 de los bits [5,4] (ver CONFIDENCE_BIT_DOC)."""
    return ((np.asarray(confidence).astype(np.uint32) >> 4) & 0b11).astype(np.uint8)
