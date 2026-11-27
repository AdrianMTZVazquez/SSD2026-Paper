"""Pipeline productor-consumidor para adquisición sin bloqueo por E/S.

Por qué ``on_new_frame`` y no ``wait_for_frame``
------------------------------------------------
En ifm3d v1.7.0 ``wait_for_frame()`` devuelve un future que sólo se resuelve
con el SIGUIENTE frame: los que llegan mientras el host procesa el anterior se
pierden en el host sin aviso. ``on_new_frame`` se invoca para CADA frame que el
SDK organiza, desde su hilo de E/S.

Flujo
-----
hilo E/S del SDK (productor)        hilo escritor (consumidor)       hilo del notebook
  callback: sello de tiempo host  ->  cola acotada (FIFO)  ->  H5FrameWriter.append
            copia de buffers                                     detección de saltos
            put() bloqueante                                  supervisor: objetivo,
                                                              timeouts, Ctrl+C/Interrupt

* Orden: un solo productor + FIFO + un solo consumidor => orden de llegada.
* Memoria acotada: ``queue_max_frames`` (~1.3 MB por frame con todos los canales).
* Cola llena: el callback BLOQUEA (contrapresión TCP hacia la cámara) y se
  registra el evento. Nunca se descarta un frame en silencio. Si el escritor no
  avanza durante ``max_block_s`` la sesión se aborta y el frame se registra como
  ``frame_rejected_writer_stalled``.
* Sin retardos artificiales entre frames; sin impresión por frame.
* Los frames posteriores al objetivo (llegan mientras se detiene el stream) no
  forman parte de la secuencia solicitada: se cuentan y registran explícitamente.
"""

from __future__ import annotations

import queue
import threading
import time
import traceback
from dataclasses import dataclass, field
from typing import Any, Callable, Mapping, Protocol, Sequence

import numpy as np

from .camera import CameraError, extract_frame, start_grabber, stop_grabber

_STOP = object()
UINT32_MOD = 2 ** 32


class FrameSink(Protocol):
    def append(self, record: Mapping[str, Any]) -> None: ...
    def close(self) -> None: ...


class MemorySink:
    """Sumidero en memoria (diagnóstico previo; nada se escribe a disco)."""

    def __init__(self) -> None:
        self.records: list[dict[str, Any]] = []

    def append(self, record: Mapping[str, Any]) -> None:
        self.records.append(dict(record))

    def close(self) -> None:
        pass


class _NullLog:
    def log(self, *args: Any, **kwargs: Any) -> None:
        pass


@dataclass
class StopCondition:
    frame_count: int | None = None
    duration_s: float | None = None

    def __post_init__(self) -> None:
        if (self.frame_count is None) == (self.duration_s is None):
            raise ValueError("StopCondition requiere exactamente frame_count o duration_s.")


@dataclass
class SessionStats:
    requested_frames: int | None = None
    requested_duration_s: float | None = None
    callbacks: int = 0
    received_frames: int = 0  # extraídos y aceptados en la secuencia
    extraction_failures: int = 0
    incomplete_frames: int = 0  # recibidos con algún canal ausente
    frames_after_target: int = 0
    rejected_frames: int = 0  # no almacenados por escritor detenido (aborta)
    stored_frames: int = 0
    timeouts: int = 0
    backpressure_events: int = 0
    max_queue_depth: int = 0
    sensor_gap_events: int = 0
    estimated_missing_frames: int = 0
    sensor_counter_anomalies: int = 0
    first_frame_monotonic_ns: int | None = None
    last_frame_monotonic_ns: int | None = None
    start_utc: str | None = None
    end_utc: str | None = None
    stream_start_monotonic_ns: int | None = None
    stream_stop_monotonic_ns: int | None = None
    termination: str = "not_started"
    errors: list[str] = field(default_factory=list)

    def as_dict(self) -> dict[str, Any]:
        return dict(self.__dict__)


def _utc() -> str:
    from datetime import datetime, timezone

    return datetime.now(timezone.utc).isoformat()


class AcquisitionSession:
    """Una sesión de streaming: abre, adquiere hasta la condición, cierra.

    ``run()`` bloquea el hilo que la llama (el notebook) hasta terminar. Una
    interrupción (``KeyboardInterrupt``: botón *Interrupt* de Jupyter) detiene
    el stream, vacía la cola al disco y cierra los archivos ordenadamente.
    """

    def __init__(self, grabber: Any, buffer_ids: Sequence[Any], channel_ids: Mapping[str, Any],
                 sink: FrameSink, stop: StopCondition, *, log: Any | None = None,
                 queue_max_frames: int = 256, frame_timeout_s: float = 1.0,
                 abort_after_no_frames_s: float = 10.0, max_block_s: float = 30.0,
                 stabilization_delay_s: float = 0.0, progress: Callable[[SessionStats], None] | None = None,
                 progress_every_s: float = 5.0, start_timeout_ms: int = 5000):
        self.grabber = grabber
        self.buffer_ids = list(buffer_ids)
        self.channel_ids = dict(channel_ids)
        self.sink = sink
        self.stop = stop
        self.log = log or _NullLog()
        self.queue: "queue.Queue[Any]" = queue.Queue(maxsize=int(queue_max_frames))
        self.frame_timeout_s = float(frame_timeout_s)
        self.abort_after_no_frames_s = float(abort_after_no_frames_s)
        self.max_block_s = float(max_block_s)
        self.stabilization_delay_s = float(stabilization_delay_s)
        self.progress = progress
        self.progress_every_s = float(progress_every_s)
        self.start_timeout_ms = int(start_timeout_ms)

        self.stats = SessionStats(requested_frames=stop.frame_count, requested_duration_s=stop.duration_s)
        self._lock = threading.Lock()
        self._accepting = threading.Event()
        self._target_reached = threading.Event()
        self._abort = threading.Event()
        self._writer_error: BaseException | None = None
        self._writer_thread: threading.Thread | None = None
        self._last_sensor_count: int | None = None
        self.sensor_gaps: list[dict[str, int]] = []

    # ------------------------------------------------------------------ productor
    def _on_frame(self, frame: Any) -> None:
        t_wall = time.time_ns()
        t_mono = time.perf_counter_ns()
        try:
            with self._lock:
                self.stats.callbacks += 1
            if not self._accepting.is_set():
                return
            if self._target_reached.is_set():
                with self._lock:
                    self.stats.frames_after_target += 1
                return
            try:
                data = extract_frame(frame, self.channel_ids)
            except Exception as exc:
                with self._lock:
                    self.stats.extraction_failures += 1
                    idx = self.stats.received_frames
                self.log.log("frame_extract_failed", frame_index=idx,
                             detail=f"{type(exc).__name__}: {exc}")
                return
            with self._lock:
                index = self.stats.received_frames
                self.stats.received_frames += 1
                if self.stats.first_frame_monotonic_ns is None:
                    self.stats.first_frame_monotonic_ns = t_mono
                self.stats.last_frame_monotonic_ns = t_mono
                if data["missing"]:
                    self.stats.incomplete_frames += 1
                reached = self._reached(index + 1, t_mono)
            if data["missing"]:
                self.log.log("frame_incomplete", frame_index=index,
                             sensor_frame_count=data["sensor_frame_count"],
                             detail="missing channels: " + ",".join(data["missing"]))
            record = {**data, "frame_index": index, "host_time_unix_ns": t_wall, "host_monotonic_ns": t_mono}
            self._enqueue(record)
            if reached:
                self._target_reached.set()
        except BaseException as exc:  # nunca propagar al hilo C++ del SDK
            with self._lock:
                self.stats.errors.append(f"callback: {type(exc).__name__}: {exc}")
            self._abort.set()

    def _reached(self, n_received: int, t_mono: int) -> bool:
        if self.stop.frame_count is not None:
            return n_received >= self.stop.frame_count
        first = self.stats.first_frame_monotonic_ns or t_mono
        return (t_mono - first) / 1e9 >= float(self.stop.duration_s)

    def _enqueue(self, record: dict[str, Any]) -> None:
        try:
            self.queue.put_nowait(record)
        except queue.Full:
            t0 = time.monotonic()
            with self._lock:
                self.stats.backpressure_events += 1
            self.log.log("queue_full_backpressure", frame_index=record["frame_index"],
                         sensor_frame_count=record["sensor_frame_count"],
                         count=self.queue.qsize(), detail="producer blocked; camera stream back-pressured")
            while True:
                try:
                    self.queue.put(record, timeout=0.5)
                    break
                except queue.Full:
                    writer_dead = self._writer_thread is not None and not self._writer_thread.is_alive()
                    if writer_dead or time.monotonic() - t0 > self.max_block_s:
                        with self._lock:
                            self.stats.rejected_frames += 1
                            self.stats.errors.append(
                                f"frame {record['frame_index']} rejected: writer stalled "
                                f"({'dead' if writer_dead else f'>{self.max_block_s:g}s'})")
                        self.log.log("frame_rejected_writer_stalled", frame_index=record["frame_index"],
                                     sensor_frame_count=record["sensor_frame_count"],
                                     detail="NOT STORED; session aborted")
                        self._abort.set()
                        return
        depth = self.queue.qsize()
        if depth > self.stats.max_queue_depth:
            with self._lock:
                self.stats.max_queue_depth = depth

    # ------------------------------------------------------------------ consumidor
    def _writer_loop(self) -> None:
        try:
            while True:
                item = self.queue.get()
                if item is _STOP:
                    break
                self._check_sensor_counter(item)
                self.sink.append(item)
                with self._lock:
                    self.stats.stored_frames += 1
        except BaseException as exc:
            self._writer_error = exc
            with self._lock:
                self.stats.errors.append("writer: " + "".join(traceback.format_exception_only(type(exc), exc)).strip())
            self.log.log("writer_failed", detail=f"{type(exc).__name__}: {exc}")
            self._abort.set()

    def _check_sensor_counter(self, record: Mapping[str, Any]) -> None:
        count = int(record["sensor_frame_count"])
        prev = self._last_sensor_count
        self._last_sensor_count = count
        if prev is None:
            return
        delta = (count - prev) % UINT32_MOD
        if delta == 1:
            return
        if delta == 0 or delta > UINT32_MOD // 2:
            self.stats.sensor_counter_anomalies += 1
            self.log.log("sensor_counter_anomaly", frame_index=record["frame_index"],
                         sensor_frame_count=count, count=int(delta),
                         detail=f"previous={prev}; repeated or decreasing counter")
            return
        missing = int(delta - 1)
        self.stats.sensor_gap_events += 1
        self.stats.estimated_missing_frames += missing
        self.sensor_gaps.append({"frame_index": int(record["frame_index"]), "previous": prev,
                                 "current": count, "estimated_missing": missing})
        self.log.log("sensor_frame_gap", frame_index=record["frame_index"], sensor_frame_count=count,
                     count=missing, detail=f"previous={prev}")

    # ------------------------------------------------------------------ control
    def run(self) -> SessionStats:
        st = self.stats
        st.start_utc = _utc()
        self.log.log("session_start", detail=f"stop={self.stop}")
        self._writer_thread = threading.Thread(target=self._writer_loop, name="h5-writer", daemon=True)
        self._writer_thread.start()
        self.grabber.on_new_frame(self._on_frame)
        interrupted = False
        try:
            if self.stabilization_delay_s > 0:
                self.log.log("stabilization_delay", detail=f"{self.stabilization_delay_s:g} s before streaming")
                time.sleep(self.stabilization_delay_s)
            self._accepting.set()
            start_grabber(self.grabber, self.buffer_ids, self.start_timeout_ms)
            st.stream_start_monotonic_ns = time.perf_counter_ns()
            self.log.log("stream_started")
            self._supervise()
        except KeyboardInterrupt:
            interrupted = True
            self.log.log("operator_interrupt", detail="KeyboardInterrupt / Jupyter interrupt")
        except CameraError as exc:
            st.errors.append(f"camera: {exc}")
            self.log.log("camera_error", detail=str(exc))
        finally:
            self._accepting.clear()
            try:
                stop_grabber(self.grabber, self.start_timeout_ms)
                st.stream_stop_monotonic_ns = time.perf_counter_ns()
                self.log.log("stream_stopped")
            except Exception as exc:
                st.errors.append(f"stop: {type(exc).__name__}: {exc}")
                self.log.log("stream_stop_failed", detail=str(exc))
            self._drain_and_close()
            st.end_utc = _utc()
            if interrupted:
                st.termination = "interrupted_by_operator"
            elif self._abort.is_set() or st.errors:
                st.termination = "aborted_error"
            elif self._target_reached.is_set():
                st.termination = "target_reached"
            else:
                st.termination = "stopped_without_target"
            self.log.log("session_end", count=st.stored_frames, detail=st.termination)
        return st

    def _supervise(self) -> None:
        st = self.stats
        last_progress = time.monotonic()
        in_timeout = False
        stream_start = time.perf_counter()
        while not self._target_reached.is_set():
            if self._abort.is_set():
                return
            time.sleep(0.05)
            now_ns = time.perf_counter_ns()
            last = st.last_frame_monotonic_ns
            ref_ns = last if last is not None else int(stream_start * 1e9)
            silent_s = (now_ns - ref_ns) / 1e9
            if silent_s > self.frame_timeout_s:
                if not in_timeout:
                    in_timeout = True
                    with self._lock:
                        st.timeouts += 1
                    self.log.log("frame_timeout", frame_index=st.received_frames,
                                 detail=f"no frame for > {self.frame_timeout_s:g} s")
                if silent_s > self.abort_after_no_frames_s:
                    st.errors.append(f"no frames for {silent_s:.1f} s; aborted")
                    self.log.log("aborted_no_frames", detail=f"{silent_s:.1f} s without frames")
                    self._abort.set()
                    return
            elif in_timeout:
                in_timeout = False
                self.log.log("frames_resumed", frame_index=st.received_frames)
            # duración: también se cumple aunque no lleguen frames nuevos
            if (self.stop.duration_s is not None and st.first_frame_monotonic_ns is not None
                    and (now_ns - st.first_frame_monotonic_ns) / 1e9 >= self.stop.duration_s):
                self._target_reached.set()
            if self.progress and time.monotonic() - last_progress >= self.progress_every_s:
                last_progress = time.monotonic()
                self.progress(st)

    def _drain_and_close(self) -> None:
        # El productor ya no acepta frames; el centinela va al final de la FIFO.
        while True:
            try:
                self.queue.put(_STOP, timeout=1.0)
                break
            except queue.Full:
                if self._writer_thread is None or not self._writer_thread.is_alive():
                    break
        if self._writer_thread is not None:
            self._writer_thread.join()
        leftover = 0
        while True:
            try:
                item = self.queue.get_nowait()
            except queue.Empty:
                break
            if item is not _STOP:
                leftover += 1
        if leftover:
            self.stats.rejected_frames += leftover
            self.stats.errors.append(f"{leftover} queued frames not stored (writer failed)")
            self.log.log("frames_not_stored_writer_failed", count=leftover)
        try:
            self.sink.close()
        except Exception as exc:
            self.stats.errors.append(f"sink close: {type(exc).__name__}: {exc}")
            self.log.log("sink_close_failed", detail=str(exc))


def records_to_arrays(records: Sequence[Mapping[str, Any]]) -> dict[str, np.ndarray]:
    """Apila registros en memoria (diagnóstico) a arrays por canal."""
    out: dict[str, np.ndarray] = {}
    if not records:
        return out
    names = sorted({k for r in records for k in r["channels"]})
    for name in names:
        arrays = [r["channels"][name] for r in records if name in r["channels"]]
        out[name] = np.stack(arrays)
    out["sensor_frame_count"] = np.array([r["sensor_frame_count"] for r in records], dtype=np.int64)
    out["host_monotonic_ns"] = np.array([r["host_monotonic_ns"] for r in records], dtype=np.int64)
    out["sensor_timestamp_n"] = np.array([len(r["sensor_timestamps_us"]) for r in records], dtype=np.int64)
    out["sensor_timestamp_us"] = np.array(
        [(r["sensor_timestamps_us"] or [-1])[0] for r in records], dtype=np.int64)
    return out
