"""Pruebas del mapa de incertidumbre (sin hardware). Ejecutar desde SSD/:

    python -m unittest tests.test_noise_model -v
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from itof_acquisition.noise_model import (  # noqa: E402
    DEFAULT_MODEL, NoiseModel, classify_exposure, expected_after_averaging, frames_needed, noise_map,
)

ROOT = Path(__file__).resolve().parents[1]


class TestNoiseModel(unittest.TestCase):
    def test_classification_by_ratio(self):
        # cocientes reales: ~2.5 (larga) y ~0.06 (corta); el umbral es 0.5
        amp = np.array([250.0, 6.0, 49.0, 51.0])
        namp = np.array([100.0, 100.0, 100.0, 100.0])
        np.testing.assert_array_equal(classify_exposure(amp, namp), [False, True, True, False])

    def test_sigma_matches_published_values(self):
        # Tabla II del manuscrito: predicciones en las distancias de validación
        s = DEFAULT_MODEL.sigma([650, 1000, 1350], [True, True, True])
        np.testing.assert_allclose(s, [19.75, 33.51, 56.83], atol=0.01)
        s = DEFAULT_MODEL.sigma([1350, 1700], [False, False])
        np.testing.assert_allclose(s, [5.53, 7.08], atol=0.01)

    def test_noise_map_invalid_and_regimes(self):
        amp = np.array([[250.0, 6.0], [250.0, 250.0]], dtype=np.float32)
        namp = np.full((2, 2), 100.0, dtype=np.float32)
        z = np.array([[1350.0, 1350.0], [0.0, 1350.0]], dtype=np.float32)
        conf = np.array([[0, 0], [0, 1]], dtype=np.uint8)
        sigma, short = noise_map(amp, namp, z, confidence=conf)
        self.assertEqual(sigma.shape, (2, 2))
        self.assertAlmostEqual(float(sigma[0, 0]), 5.53, places=2)
        self.assertAlmostEqual(float(sigma[0, 1]), 56.83, places=1)
        self.assertTrue(np.isnan(sigma[1, 0]) and np.isnan(sigma[1, 1]))
        self.assertTrue(short[0, 1] and not short[0, 0])

    def test_distance_is_clipped_to_characterized_range(self):
        sigma, _ = noise_map(np.array([250.0]), np.array([100.0]), np.array([3000.0]))
        self.assertAlmostEqual(float(sigma[0]), float(DEFAULT_MODEL.sigma(1800, False)), places=4)
        sigma, _ = noise_map(np.array([250.0]), np.array([100.0]), np.array([3000.0]), clip_to_range=False)
        self.assertGreater(float(sigma[0]), float(DEFAULT_MODEL.sigma(1800, False)))

    def test_averaging_and_floor(self):
        s = DEFAULT_MODEL.sigma(1500, False)
        self.assertAlmostEqual(float(expected_after_averaging(s, 1, False)), float(np.hypot(s, 2.39)), places=6)
        self.assertLess(float(expected_after_averaging(s, 3000, False)), 2.40)
        self.assertTrue(np.isinf(frames_needed(s, 2.0, False)))          # bajo el piso
        n = frames_needed(s, 3.0, False)
        self.assertLessEqual(float(expected_after_averaging(s, n, False)), 3.0)
        self.assertGreater(float(expected_after_averaging(s, n - 1, False)), 3.0)

    def test_from_json_matches_defaults(self):
        numbers = ROOT / "data" / "derived" / "paper_numbers.json"
        plane = ROOT / "data" / "derived" / "plane_averaging_summary.csv"
        if not (numbers.exists() and plane.exists()):
            self.skipTest("datos derivados no disponibles")
        m = NoiseModel.from_json(numbers, plane)
        for k in ("a_long", "b_long", "a_short", "b_short"):
            self.assertAlmostEqual(getattr(m, k), getattr(DEFAULT_MODEL, k), places=4)
        self.assertAlmostEqual(m.floor_long_mm, DEFAULT_MODEL.floor_long_mm, places=2)
        self.assertAlmostEqual(m.floor_short_mm, DEFAULT_MODEL.floor_short_mm, places=2)


if __name__ == "__main__":
    unittest.main()
