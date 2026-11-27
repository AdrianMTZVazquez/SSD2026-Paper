"""Pruebas SIMULADAS (sin hardware). Ejecutar desde SSD/:

    python -m unittest discover -s tests -v

Ninguna de estas pruebas valida el comportamiento de la O3D303 real.
"""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

import h5py
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from itof_acquisition import simulation  # noqa: E402
from itof_acquisition.batch import pending_in_measurement, run_batch  # noqa: E402
from itof_acquisition.planner import archive_session, plan_next_acquisition  # noqa: E402
from itof_acquisition.config import (  # noqa: E402
    AcquisitionConfig, ConfigurationError, session_dir, validate_config,
)
from itof_acquisition.session import open_camera, run_acquisition, run_quality_check, snapshot_camera  # noqa: E402
from itof_acquisition.storage import create_session_dir  # noqa: E402
from itof_acquisition.verify import verify_session  # noqa: E402


def _cfg(root: Path, **kw) -> AcquisitionConfig:
    base = dict(output_root=root, campaign="characterization", measurement_id="C03",
                ground_truth_mm=1201.0, repetition=1, frame_count=60,
                allow_protocol_deviation=True, simulated=True)
    base.update(kw)
    return AcquisitionConfig(**base)


class SimTestCase(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name) / "data"
        G = simulation.SimulatedFrameGrabber
        G.skip_counter_at, G.pause_at, G.drop_channel_at, G.host_timestamps = {}, {}, {}, False

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def _run(self, cfg: AcquisitionConfig, **kw):
        ctx = open_camera(simulated=True)
        snap = snapshot_camera(ctx)
        qc, _ = run_quality_check(ctx, n_frames=20, ground_truth_mm=cfg.ground_truth_mm, camera_snapshot=snap)
        return run_acquisition(ctx, cfg, reviewed_snapshot=snap, qc_report=qc, progress=None, **kw)


class TestConfig(SimTestCase):
    def test_rejects_out_of_range_distance(self):
        with self.assertRaises(ConfigurationError):
            validate_config(_cfg(self.root, ground_truth_mm=1900.0, measurement_id="C05"))

    def test_rejects_wrong_campaign_and_repetition(self):
        with self.assertRaises(ConfigurationError):
            validate_config(_cfg(self.root, campaign="validation"))
        with self.assertRaises(ConfigurationError):
            validate_config(_cfg(self.root, repetition=4))

    def test_protocol_deviation_requires_flag(self):
        with self.assertRaises(ConfigurationError):
            validate_config(_cfg(self.root, allow_protocol_deviation=False))
        validate_config(_cfg(self.root, frame_count=3000, allow_protocol_deviation=False))

    def test_thermal_requires_duration(self):
        with self.assertRaises(ConfigurationError):
            validate_config(_cfg(self.root, campaign="thermal", measurement_id="T01", frame_count=10))

    def test_simulated_never_in_raw(self):
        self.assertIn("simulated", session_dir(_cfg(self.root)).parts)
        self.assertNotIn("simulated", session_dir(_cfg(self.root, simulated=False)).parts)

    def test_never_overwrite(self):
        p = self.root / "x"
        create_session_dir(p)
        with self.assertRaises(FileExistsError):
            create_session_dir(p)


class TestAcquisition(SimTestCase):
    def test_clean_session_success(self):
        cfg = _cfg(self.root)
        report = self._run(cfg)
        self.assertEqual(report["final_status"], "SUCCESS", report["failed_checks"])
        path = session_dir(cfg)
        for name in ("frames.h5", "metadata.json", "camera_config.json", "acquisition_log.csv", "quality_report.json"):
            self.assertTrue((path / name).is_file(), name)
        with h5py.File(path / "frames.h5", "r") as f:
            self.assertEqual(int(f["session/committed_frames"][()]), 60)
            self.assertEqual(f["frames/z"].shape, (60, 264, 352))
            self.assertEqual(f["frames/z"].dtype, np.int16)
            self.assertEqual(f["frames/confidence"].dtype, np.uint8)
            self.assertEqual(f["frames/exposure_times_us"][0].tolist(), [2266, 45, 0])
            # el borde inválido conserva sus bits completos y z=0 viene del "firmware"
            self.assertEqual(int(f["frames/confidence"][0, 0, 0]), 0b111001)
            np.testing.assert_array_equal(f["frames/frame_index"][:], np.arange(60))
        meta = json.loads((path / "metadata.json").read_text(encoding="utf-8"))
        self.assertFalse(meta["grabber"]["masking_active"])
        self.assertTrue(meta["grabber"]["masking_default"])
        # una segunda sesión con la misma repetición no sobrescribe
        with self.assertRaises(FileExistsError):
            self._run(cfg)

    def test_sensor_gaps_and_incomplete_frames_detected(self):
        G = simulation.SimulatedFrameGrabber
        G.skip_counter_at = {10: 2, 30: 1}
        G.drop_channel_at = {5: simulation.buffer_id.AMPLITUDE_IMAGE}
        report = self._run(_cfg(self.root))
        self.assertEqual(report["counts"]["estimated_missing_frames"], 3)
        self.assertEqual(report["final_status"], "COMPLETED_WITH_ANOMALIES")
        self.assertTrue(report["integrity_verified"])

    def test_timeout_logged(self):
        G = simulation.SimulatedFrameGrabber
        G.pause_at = {15: 1.6}
        report = self._run(_cfg(self.root), frame_timeout_s=0.5)
        self.assertGreaterEqual(report["log_event_counts"].get("frame_timeout", 0), 1)
        self.assertEqual(report["counts"]["stored_frames"], 60)

    def test_host_timestamp_fallback_is_informational(self):
        # Referencia temporal = reloj del PC: el origen del timestamp del sensor
        # se reporta, pero no altera el estado final.
        simulation.SimulatedFrameGrabber.host_timestamps = True
        report = self._run(_cfg(self.root))
        self.assertEqual(report["sensor_timestamp_source"], ["host_clock_fallback_chunk_header_v1"])
        self.assertEqual(report["final_status"], "SUCCESS", report["failed_checks"])
        info = [c for c in report["failed_checks"] if c["check"] == "sensor_timestamps_from_sensor_clock"]
        self.assertTrue(info and info[0]["informational"])

    def test_duration_mode(self):
        cfg = _cfg(self.root, campaign="thermal", measurement_id="T01", frame_count=None,
                   duration_s=3.0, ground_truth_mm=1200.0)
        report = self._run(cfg)
        self.assertIn(report["final_status"], ("SUCCESS",), report["failed_checks"])
        self.assertGreater(report["counts"]["stored_frames"], 50)

    def test_small_queue_backpressure_no_loss(self):
        report = self._run(_cfg(self.root), queue_max_frames=2)
        self.assertEqual(report["counts"]["stored_frames"], 60)
        self.assertTrue(report["integrity_verified"])

    def test_temperature_recorded_per_frame(self):
        cfg = _cfg(self.root)
        report = self._run(cfg)
        self.assertTrue(report["illumination_temp_check"]["plausible"], report["illumination_temp_check"])
        with h5py.File(session_dir(cfg) / "frames.h5", "r") as f:
            t = f["frames/illumination_temp_c"][:]
        self.assertEqual(t.shape, (60,))
        self.assertTrue(np.all((t > 30) & (t < 50)))
        self.assertGreater(t[-1], t[0])  # el simulador se calienta 0.001 °C/frame

    def test_garbage_temperature_flagged(self):
        from itof_acquisition.quality import temperature_plausibility

        # 4 bytes de una imagen int16 interpretados como float32 (lo que entregaría
        # el SDK si el firmware no enviara 'temp_illu')
        garbage = np.array([[1200, 1203], [0, 0], [-5, 300]], dtype=np.int16).view(np.float32).ravel()
        self.assertFalse(temperature_plausibility(garbage)["plausible"])
        self.assertFalse(temperature_plausibility(np.array([41.0, 41.0]), {"Device/TemperatureIllu": "60"})["plausible"])
        self.assertTrue(temperature_plausibility(np.array([41.0, 41.1]), {"Device/TemperatureIllu": "41.2"})["plausible"])

    def test_truncated_file_detected(self):
        cfg = _cfg(self.root)
        self._run(cfg)
        path = session_dir(cfg)
        with h5py.File(path / "frames.h5", "a") as f:
            f["session/committed_frames"][()] = 999
        self.assertEqual(verify_session(path)["final_status"], "INTEGRITY_FAILED")


class TestPlannerAndBatch(SimTestCase):
    def _batch_cfg(self, **kw) -> AcquisitionConfig:
        base = dict(campaign="validation", measurement_id="V01", ground_truth_mm=652.0,
                    frame_count=15, extra={"ruler_wall_offset_mm": 31})
        base.update(kw)
        return _cfg(self.root, **base)

    def _start(self):
        ctx = open_camera(simulated=True)
        snap = snapshot_camera(ctx)
        qc, _ = run_quality_check(ctx, n_frames=10, ground_truth_mm=652.0, camera_snapshot=snap)
        return ctx, snap, qc

    def test_planner_first_slot_nominal_gt_and_move(self):
        plan = plan_next_acquisition(self.root, simulated=True)
        self.assertEqual((plan.spec.measurement_id, plan.repetition), ("C01", 1))
        self.assertEqual(plan.ground_truth_mm, 500.0)
        self.assertTrue(plan.move_target)

    def test_batch_runs_consecutive_reps_and_inherits_gt(self):
        ctx, snap, qc = self._start()
        rows = run_batch(ctx, self._batch_cfg(), reviewed_snapshot=snap, qc_report=qc, max_reps=3)
        self.assertEqual([r["repetition"] for r in rows], [1, 2, 3])
        self.assertTrue(all(r["final_status"] == "SUCCESS" for r in rows))
        metas = [json.loads((Path(r["path"]) / "metadata.json").read_text(encoding="utf-8")) for r in rows]
        self.assertEqual(len({m["request"]["extra"]["batch_id"] for m in metas}), 1)
        self.assertEqual([m["request"]["extra"]["batch_index"] for m in metas], [1, 2, 3])
        self.assertEqual(metas[0]["request"]["extra"]["ruler_wall_offset_mm"], 31)
        plan = plan_next_acquisition(self.root, simulated=True, measurement_id="V01")
        self.assertEqual((plan.repetition, plan.ground_truth_mm, plan.move_target), (4, 652.0, False))
        self.assertEqual(pending_in_measurement(self._batch_cfg())[0], 4)

    def test_batch_stops_on_blocked_slot(self):
        ctx, snap, qc = self._start()
        create_session_dir(session_dir(self._batch_cfg(repetition=1)))  # carpeta sin metadata
        rows = run_batch(ctx, self._batch_cfg(), reviewed_snapshot=snap, qc_report=qc, max_reps=3)
        self.assertEqual(rows, [])
        self.assertFalse(session_dir(self._batch_cfg(repetition=2)).exists())
        archived = archive_session(session_dir(self._batch_cfg(repetition=1)), "prueba")
        self.assertEqual(archived.name, "rep_01_prueba")
        self.assertEqual(plan_next_acquisition(self.root, simulated=True, measurement_id="V01").repetition, 1)

    def test_batch_stops_on_anomaly(self):
        ctx, snap, qc = self._start()
        simulation.SimulatedFrameGrabber.skip_counter_at = {5: 1}
        rows = run_batch(ctx, self._batch_cfg(), reviewed_snapshot=snap, qc_report=qc, max_reps=3)
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["final_status"], "COMPLETED_WITH_ANOMALIES")


if __name__ == "__main__":
    unittest.main()
