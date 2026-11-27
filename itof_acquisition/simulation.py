"""Cámara SIMULADA para pruebas sin hardware.

Reproduce la interfaz mínima de ifm3dpy usada por este paquete (Device,
FrameGrabber, Frame, buffer_id). Los valores son sintéticos y NO tienen valor
científico: toda sesión simulada queda marcada ``simulated=True`` y se escribe
bajo ``data/simulated/``, nunca bajo ``data/raw/``.

Permite inyectar saltos del contador del sensor, pausas (timeouts), canales
ausentes y timestamps de host (encabezado v1) para probar la detección.
"""

from __future__ import annotations

import threading
import time
from datetime import datetime
from types import SimpleNamespace
from typing import Any, Callable, Iterable

import numpy as np

SIMULATOR_VERSION = "simulated-0.1"
H, W = 264, 352

buffer_id = SimpleNamespace(**{name: name for name in (
    "RADIAL_DISTANCE_IMAGE", "NORM_AMPLITUDE_IMAGE", "AMPLITUDE_IMAGE", "CARTESIAN_X_COMPONENT",
    "CARTESIAN_Y_COMPONENT", "CARTESIAN_Z_COMPONENT", "CONFIDENCE_IMAGE", "EXPOSURE_TIME",
    "ILLUMINATION_TEMP", "INTRINSIC_CALIB", "INVERSE_INTRINSIC_CALIBRATION", "EXTRINSIC_CALIB",
    "UNIT_VECTOR_ALL",
)})


class _Awaitable:
    def __init__(self, value: Any = True):
        self._value = value

    def wait_for(self, timeout_ms: int) -> Any:
        return self._value


class SimulatedFrame:
    def __init__(self, buffers: dict[str, np.ndarray], frame_count: int, stamps: list[datetime]):
        self._buffers = buffers
        self._count = frame_count
        self._stamps = stamps

    def has_buffer(self, bid: str) -> bool:
        return bid in self._buffers

    def get_buffer(self, bid: str, index: int = 0) -> np.ndarray:
        return self._buffers[bid]

    def get_buffers(self) -> list[str]:
        return list(self._buffers)

    def timestamps(self) -> list[datetime]:
        return list(self._stamps)

    def frame_count(self) -> int:
        return self._count


class SimulatedDevice:
    """Configuración en memoria con la forma de ``to_json()`` de una O3D."""

    def __init__(self, ip: str = "0.0.0.0", *, distance_mm: float = 1200.0, fps: float = 25.0):
        self.ip = ip
        self.distance_mm = float(distance_mm)
        self.fps = float(fps)
        self.temperature_c = 40.0
        self._config = {
            "ifm3d": {
                "_": {"ifm3d_version": SIMULATOR_VERSION, "Date": "simulated",
                      "SWVersion": {"IFM_Software": "simulated"}, "HWInfo": {"Mainboard": "simulated"}},
                "Device": {"ActiveApplication": "1", "ArticleNumber": "O3D303-SIM", "Name": "simulated",
                           "TemperatureIllu": "40.0"},
                "Net": {"StaticIPv4Address": ip},
                "Time": {"CurrentTime": "0"},
                "Apps": [{"Index": "1", "Id": "1", "Name": "sim_app", "TriggerMode": "1",
                          "Imager": {"Type": "under5m_moderate", "ExposureTime": "2266",
                                     "ExposureTimeRatio": "50", "FrameRate": str(fps),
                                     "SpatialFilterType": "0", "TemporalFilterType": "0",
                                     "MinimumAmplitude": "42", "SymmetryThreshold": "0.4"}}],
            }
        }

    def device_type(self, use_cached: bool = True) -> str:
        return "O3D303-SIMULATED"

    def who_am_i(self) -> str:
        return "O3D (simulated)"

    def firmware_version(self) -> str:
        return "0.0.0-simulated"

    def device_parameter(self, key: str) -> str:
        values = {"ArticleNumber": "O3D303-SIM", "Name": "simulated", "PcicTcpPort": "50010"}
        if key not in values:
            raise RuntimeError(f"parameter {key} not available (simulated)")
        return values[key]

    def to_json(self) -> dict:
        import copy

        cfg = copy.deepcopy(self._config)
        cfg["ifm3d"]["Device"]["TemperatureIllu"] = f"{self.temperature_c:.2f}"
        return cfg


class SimulatedFrameGrabber:
    """Emite frames desde un hilo propio al ritmo ``device.fps``.

    Parámetros de inyección (atributos de clase para configurarlos en pruebas):
    ``skip_counter_at`` índices de frame emitido tras los cuales el contador del
    sensor salta (simula pérdidas en la cámara); ``pause_at`` {índice: s};
    ``drop_channel_at`` {índice: buffer}; ``host_timestamps`` simula encabezado v1.
    """

    skip_counter_at: dict[int, int] = {}
    pause_at: dict[int, float] = {}
    drop_channel_at: dict[int, str] = {}
    host_timestamps: bool = False
    seed: int = 0

    def __init__(self, device: SimulatedDevice):
        self.device = device
        self._masking = True  # como ifm3d con O3D
        self._running = threading.Event()
        self._thread: threading.Thread | None = None
        self._callback: Callable[[SimulatedFrame], None] | None = None
        self._requested: list[str] = []
        self._latest: SimulatedFrame | None = None
        self._latest_cond = threading.Condition()
        self._rng = np.random.default_rng(self.seed)

    def is_masking(self) -> bool:
        return self._masking

    def set_masking(self, mask: bool) -> None:
        self._masking = bool(mask)

    def is_running(self) -> bool:
        return self._running.is_set()

    def on_new_frame(self, callback: Callable[[SimulatedFrame], None]) -> None:
        self._callback = callback

    def start(self, buffers: Iterable[str] = ()) -> _Awaitable:
        self._requested = list(buffers)
        self._running.set()
        self._thread = threading.Thread(target=self._loop, name="sim-grabber", daemon=True)
        self._thread.start()
        return _Awaitable(True)

    def stop(self) -> _Awaitable:
        self._running.clear()
        if self._thread is not None:
            self._thread.join(timeout=5)
        return _Awaitable(True)

    def wait_for_frame(self) -> Any:
        grabber = self

        class _W:
            def wait_for(self, timeout_ms: int):
                with grabber._latest_cond:
                    ok = grabber._latest_cond.wait(timeout_ms / 1000)
                    return (ok and grabber._latest is not None), grabber._latest
        return _W()

    # --------------------------------------------------------------- frames
    def _make(self, emitted: int, counter: int) -> SimulatedFrame:
        d = self.device.distance_mm
        rng = self._rng
        yy, xx = np.mgrid[0:H, 0:W]
        z = (d + rng.normal(0, 3.0, (H, W))).round().astype(np.int16)
        x = ((xx - W / 2) * d / 215.0).astype(np.int16)
        y = ((yy - H / 2) * d / 215.0).astype(np.int16)
        r = np.sqrt(z.astype(float) ** 2 + x.astype(float) ** 2 + y.astype(float) ** 2).astype(np.uint16)
        conf = np.full((H, W), 0b110000, dtype=np.uint8)  # bits[5:4]=11 (exposición larga)
        border = (xx < 4) | (yy < 4)
        conf[border] |= 0b1001  # inválido + baja amplitud
        z[border] = 0
        r[border] = 0
        amp = rng.integers(200, 4000, (H, W), dtype=np.uint16)
        bufs = {
            buffer_id.CARTESIAN_Z_COMPONENT: z, buffer_id.CARTESIAN_X_COMPONENT: x,
            buffer_id.CARTESIAN_Y_COMPONENT: y, buffer_id.RADIAL_DISTANCE_IMAGE: r,
            buffer_id.AMPLITUDE_IMAGE: amp, buffer_id.NORM_AMPLITUDE_IMAGE: amp,
            buffer_id.CONFIDENCE_IMAGE: conf,
            buffer_id.EXPOSURE_TIME: np.array([2266, 45, 0], dtype="<u4").view(np.uint8).reshape(1, 12),
            buffer_id.ILLUMINATION_TEMP: np.array([self.device.temperature_c], dtype="<f4").view(np.uint8).reshape(1, 4),
            buffer_id.INTRINSIC_CALIB: np.zeros((1, 64), dtype=np.uint8),
            buffer_id.EXTRINSIC_CALIB: np.zeros((1, 24), dtype=np.uint8),
            buffer_id.UNIT_VECTOR_ALL: np.zeros((H, W, 3), dtype=np.float32),
        }
        bufs = {k: v for k, v in bufs.items() if k in self._requested}
        drop = self.drop_channel_at.get(emitted)
        if drop:
            bufs.pop(drop, None)
        now = datetime.now()
        stamps = [now] if self.host_timestamps else [now, now]
        return SimulatedFrame(bufs, counter, stamps)

    def _loop(self) -> None:
        period = 1.0 / self.device.fps
        counter = 1000
        emitted = 0
        next_t = time.monotonic()
        while self._running.is_set():
            pause = self.pause_at.get(emitted)
            if pause:
                time.sleep(pause)
                next_t = time.monotonic()
            frame = self._make(emitted, counter)
            with self._latest_cond:
                self._latest = frame
                self._latest_cond.notify_all()
            if self._callback is not None:
                self._callback(frame)  # bloquea como el hilo E/S real
            counter = (counter + 1 + self.skip_counter_at.get(emitted, 0)) % (2 ** 32)
            emitted += 1
            self.device.temperature_c += 0.001
            next_t += period
            delay = next_t - time.monotonic()
            if delay > 0:
                time.sleep(delay)
