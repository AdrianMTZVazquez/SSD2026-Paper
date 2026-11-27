"""Almacenamiento incremental y recuperable.

frames.h5 (HDF5, modo SWMR)
---------------------------
/frames/<canal>            (N, H, W) dtype nativo del sensor, chunk = 1 frame
/frames/exposure_times_us  (N, 3)  uint32
/frames/illumination_temp_c (N,)   float32
/frames/frame_index        (N,)    uint64  orden de recepción en el host (0..N-1)
/frames/sensor_frame_count (N,)    uint32  contador del chunk del sensor
/frames/sensor_timestamp_us (N, 2) int64   frame.timestamps() en µs Unix; -1 = ausente
/frames/sensor_timestamp_n (N,)    uint8   nº de entradas de timestamps()
/frames/host_time_unix_ns  (N,)    int64   time.time_ns() al recibir (reloj de pared)
/frames/host_monotonic_ns  (N,)    int64   time.monotonic_ns() al recibir
/frames/channel_present    (N, C)  bool    canal C presente en el frame
/frames/n_invalid_pixels   (N,)    uint32  píxeles con bit 0 activo (derivado, informativo)
/session/committed_frames  ()      int64   frames escritos Y vaciados a disco
/calibration/<buffer>              buffers estáticos de calibración (una vez)

Los datasets se dimensionan por bloques; la longitud válida es SIEMPRE
``/session/committed_frames`` (tras una interrupción puede haber filas de
relleno al final). Al cerrar normalmente se recorta a la longitud exacta.

SWMR garantiza que el archivo es legible en cada punto de ``flush`` aunque el
proceso muera después. Por eso el estado final de la sesión se guarda en los
JSON laterales (escritos de forma atómica), no como atributo del HDF5.
"""

from __future__ import annotations

import csv
import json
import os
import tempfile
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from . import LAYOUT_VERSION
from .camera import CHANNELS, CONFIDENCE_BIT_DOC, BIT_INVALID

GROWTH_BLOCK = 256


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _json_default(obj: Any) -> Any:
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, (set, tuple)):
        return list(obj)
    return str(obj)


def write_json_atomic(path: Path, payload: Any) -> None:
    """Escribe a un temporal en el mismo directorio, fsync y ``os.replace``."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            json.dump(payload, stream, indent=2, ensure_ascii=False, default=_json_default)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(tmp, path)
    except BaseException:
        if os.path.exists(tmp):
            os.remove(tmp)
        raise


def write_json_exclusive(path: Path, payload: Any) -> None:
    """Como ``write_json_atomic`` pero falla si el destino ya existe."""
    if Path(path).exists():
        raise FileExistsError(f"No se sobrescribe {path}.")
    write_json_atomic(path, payload)


def create_session_dir(path: Path) -> Path:
    """Crea el directorio de la sesión; nunca reutiliza uno existente."""
    path = Path(path)
    if path.exists():
        raise FileExistsError(
            f"Ya existe una adquisición en {path}. No se sobrescribe: elija otra "
            "repetición o mueva/renombre la carpeta existente manualmente."
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.mkdir(exist_ok=False)
    return path


class EventLog:
    """acquisition_log.csv: un renglón por EVENTO (no por frame), con flush.

    Seguro para varios hilos. Los datos por frame (timestamps, contador) viven
    en frames.h5; aquí quedan intentos fallidos, timeouts, saltos, etc.
    """

    FIELDS = (
        "host_time_utc", "host_monotonic_ns", "event", "frame_index",
        "sensor_frame_count", "count", "detail",
    )

    def __init__(self, path: Path):
        self.path = Path(path)
        self._lock = threading.Lock()
        self._stream = self.path.open("x", encoding="utf-8", newline="")
        self._writer = csv.DictWriter(self._stream, fieldnames=self.FIELDS)
        self._writer.writeheader()
        self._stream.flush()

    def log(self, event: str, *, frame_index: int | None = None,
            sensor_frame_count: int | None = None, count: int | None = None,
            detail: str = "") -> None:
        row = {
            "host_time_utc": utc_now_iso(),
            "host_monotonic_ns": time.monotonic_ns(),
            "event": event,
            "frame_index": "" if frame_index is None else frame_index,
            "sensor_frame_count": "" if sensor_frame_count is None else sensor_frame_count,
            "count": "" if count is None else count,
            "detail": detail,
        }
        with self._lock:
            if self._stream.closed:
                return
            self._writer.writerow(row)
            self._stream.flush()

    def close(self) -> None:
        with self._lock:
            if not self._stream.closed:
                self._stream.flush()
                os.fsync(self._stream.fileno())
                self._stream.close()


class H5FrameWriter:
    """Escritor HDF5 incremental. Lo usa UN solo hilo (el consumidor)."""

    def __init__(self, path: Path, *, compression: str | None = "lzf",
                 flush_every_frames: int = 50, flush_every_s: float = 2.0,
                 session_attrs: Mapping[str, Any] | None = None,
                 calibration: Mapping[str, np.ndarray] | None = None):
        import h5py  # dependencia explícita; error claro si falta

        self._h5py = h5py
        self.path = Path(path)
        if self.path.exists():
            raise FileExistsError(f"No se sobrescribe {self.path}.")
        self.compression = compression
        self.flush_every_frames = int(flush_every_frames)
        self.flush_every_s = float(flush_every_s)
        self._file = h5py.File(self.path, "w-", libver="latest")
        self._session_attrs = dict(session_attrs or {})
        self._calibration = dict(calibration or {})
        self._datasets: dict[str, Any] = {}
        self._capacity = 0
        self.n_written = 0
        self.n_committed = 0
        self.schema: dict[str, dict[str, Any]] = {}
        self._last_flush = time.monotonic()
        self._initialized = False
        self.closed = False

    # -- creación diferida: las formas y dtypes se toman del primer frame ----
    def _create(self, first: Mapping[str, Any]) -> None:
        f = self._file
        f.attrs["layout_version"] = LAYOUT_VERSION
        f.attrs["created_utc"] = utc_now_iso()
        f.attrs["confidence_bits"] = json.dumps(CONFIDENCE_BIT_DOC)
        f.attrs["committed_length_dataset"] = "/session/committed_frames"
        f.attrs["note"] = (
            "Raw sensor values, no averaging/denoising/masking by host. Valid length "
            "is /session/committed_frames. Units and dtypes per dataset attributes."
        )
        for key, value in self._session_attrs.items():
            f.attrs[key] = value if isinstance(value, (int, float, str, bool)) else json.dumps(
                value, default=_json_default)
        grp = f.create_group("frames")
        sess = f.create_group("session")
        sess.create_dataset("committed_frames", data=np.int64(0))
        if self._calibration:
            cal = f.create_group("calibration")
            for name, arr in self._calibration.items():
                cal.create_dataset(name, data=np.asarray(arr))

        specs = {c.name: c for c in CHANNELS}
        channels = first["channels"]
        self.channel_order = [c.name for c in CHANNELS if c.name in channels]
        for name in self.channel_order:
            arr = np.asarray(channels[name])
            spec = specs[name]
            shape = arr.shape
            kwargs: dict[str, Any] = {}
            if arr.ndim >= 2 and self.compression:
                kwargs.update(compression=self.compression, shuffle=True)
            ds = grp.create_dataset(
                name, shape=(0, *shape), maxshape=(None, *shape), dtype=arr.dtype,
                chunks=(1, *shape) if arr.ndim >= 1 else (GROWTH_BLOCK,),
                fillvalue=0, **kwargs,
            )
            ds.attrs["unit"] = spec.unit
            ds.attrs["description"] = spec.description
            ds.attrs["sdk_buffer_id"] = spec.buffer_name
            ds.attrs["scale_factor"] = 1.0
            ds.attrs["scale_note"] = "stored exactly as returned by ifm3dpy; physical = raw * scale_factor"
            self._datasets[name] = ds
            self.schema[name] = {"shape": list(shape), "dtype": str(arr.dtype), "unit": spec.unit}

        def scalar(name, dtype, shape=(), attrs=None):
            ds = grp.create_dataset(name, shape=(0, *shape), maxshape=(None, *shape),
                                    dtype=dtype, chunks=(GROWTH_BLOCK, *shape),
                                    fillvalue=-1 if np.dtype(dtype).kind == "i" else 0)
            for k, v in (attrs or {}).items():
                ds.attrs[k] = v
            self._datasets[name] = ds
            self.schema[name] = {"shape": list(shape), "dtype": str(np.dtype(dtype))}

        scalar("frame_index", np.uint64, attrs={"description": "host reception order, 0..N-1"})
        scalar("sensor_frame_count", np.uint32, attrs={"description": "Frame.frame_count() from sensor chunk header"})
        scalar("sensor_timestamp_us", np.int64, (2,), attrs={
            "description": "Frame.timestamps() as Unix microseconds; -1 = entry absent",
            "clock": "camera clock if sensor_timestamp_n >= 2; HOST clock if == 1 (ifm3d chunk header v1)",
            "conversion": "naive local datetime from pybind11 -> datetime.timestamp()",
        })
        scalar("sensor_timestamp_n", np.uint8, attrs={"description": "len(Frame.timestamps())"})
        scalar("host_time_unix_ns", np.int64, attrs={"clock": "host wall clock time.time_ns() at callback entry"})
        scalar("host_monotonic_ns", np.int64, attrs={
            "clock": "host time.perf_counter_ns() at callback entry (monotonic, high resolution; arbitrary origin)"})
        scalar("channel_present", np.bool_, (len(self.channel_order),), attrs={
            "channels": json.dumps(self.channel_order)})
        scalar("n_invalid_pixels", np.uint32, attrs={
            "description": f"count of pixels with confidence bit {BIT_INVALID} set (derived, informative)"})

        self._file.swmr_mode = True
        self._initialized = True

    def _ensure_capacity(self, n: int) -> None:
        if n <= self._capacity:
            return
        new_cap = max(n, self._capacity + GROWTH_BLOCK)
        for ds in self._datasets.values():
            ds.resize(new_cap, axis=0)
        self._capacity = new_cap

    def append(self, record: Mapping[str, Any]) -> None:
        """Escribe un frame en la siguiente posición (orden de llegada)."""
        if self.closed:
            raise RuntimeError("H5FrameWriter cerrado.")
        if not self._initialized:
            self._create(record)
        i = self.n_written
        self._ensure_capacity(i + 1)
        channels = record["channels"]
        present = np.zeros(len(self.channel_order), dtype=bool)
        for j, name in enumerate(self.channel_order):
            if name in channels:
                arr = np.asarray(channels[name])
                ds = self._datasets[name]
                if arr.shape != ds.shape[1:] or arr.dtype != ds.dtype:
                    raise ValueError(
                        f"Frame {i}: canal {name} con forma/dtype {arr.shape}/{arr.dtype}, "
                        f"esperado {ds.shape[1:]}/{ds.dtype}."
                    )
                ds[i] = arr
                present[j] = True
        stamps = list(record["sensor_timestamps_us"])[:2]
        stamps += [-1] * (2 - len(stamps))
        d = self._datasets
        d["frame_index"][i] = record["frame_index"]
        d["sensor_frame_count"][i] = record["sensor_frame_count"]
        d["sensor_timestamp_us"][i] = stamps
        d["sensor_timestamp_n"][i] = len(record["sensor_timestamps_us"])
        d["host_time_unix_ns"][i] = record["host_time_unix_ns"]
        d["host_monotonic_ns"][i] = record["host_monotonic_ns"]
        d["channel_present"][i] = present
        if "confidence" in channels:
            conf = np.asarray(channels["confidence"])
            d["n_invalid_pixels"][i] = int(np.count_nonzero(conf & (1 << BIT_INVALID)))
        self.n_written = i + 1
        if (self.n_written - self.n_committed >= self.flush_every_frames
                or time.monotonic() - self._last_flush >= self.flush_every_s):
            self.flush()

    def flush(self) -> None:
        if not self._initialized:
            return
        self._file["session/committed_frames"][()] = np.int64(self.n_written)
        self._file.flush()
        self.n_committed = self.n_written
        self._last_flush = time.monotonic()

    def close(self) -> None:
        if self.closed:
            return
        try:
            if self._initialized:
                self.flush()
                for ds in self._datasets.values():
                    ds.resize(self.n_written, axis=0)
                self._file.flush()
        finally:
            self._file.close()
            self.closed = True


def append_manifest_row(path: Path, row: Mapping[str, Any]) -> bool:
    """Añade una fila al manifiesto CSV de campaña. No duplica sesiones.

    Si la ruta ya está con valores distintos (sesión re-adquirida tras archivar
    la anterior), la fila se reemplaza.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    exists = path.exists()
    if exists:
        with path.open(encoding="utf-8", newline="") as stream:
            header = next(csv.reader(stream))
        if list(header) != list(row):
            raise ValueError(f"Las columnas de {path} no coinciden con la fila nueva.")
        with path.open(encoding="utf-8", newline="") as stream:
            rows = list(csv.DictReader(stream))
        new = {k: "" if v is None else str(v) for k, v in row.items()}
        matches = [i for i, r in enumerate(rows) if r.get("session_path") == new["session_path"]]
        if matches:
            if all(rows[i] == new for i in matches):
                return False
            rows = [r for r in rows if r.get("session_path") != new["session_path"]]
            rows.insert(matches[0], new)
            tmp = path.with_suffix(path.suffix + ".tmp")
            with tmp.open("w", encoding="utf-8", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=header)
                writer.writeheader()
                writer.writerows(rows)
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(tmp, path)
            return True
    with path.open("a", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(row))
        if not exists:
            writer.writeheader()
        writer.writerow(row)
        stream.flush()
        os.fsync(stream.fileno())
    return True


def read_committed(path: Path) -> int:
    import h5py

    with h5py.File(path, "r", libver="latest", swmr=True) as f:
        return int(f["session/committed_frames"][()])


__all__: Sequence[str] = (
    "EventLog", "H5FrameWriter", "append_manifest_row", "create_session_dir",
    "read_committed", "utc_now_iso", "write_json_atomic", "write_json_exclusive",
)
