"""Mapa de incertidumbre por píxel en tiempo real.

Uso en el bucle de adquisición, frame por frame::

    from itof_acquisition.noise_model import noise_map
    sigma_mm, short = noise_map(amplitude, norm_amplitude, z, confidence=confidence)

Dos modelos (ajustados en C01–C05, validados en V01–V04):

* ``NoiseModel`` (predeterminado, el del manuscrito): ln σ_r(d) = a_r + b_r·d por
  régimen de exposición r ∈ {long, short}, d en metros. Exacto en la pared
  (±11 % por caso) pero no generaliza a otra superficie (hasta +174 % en la mesa).
* ``AmplitudeNoiseModel``: ln σ = ln_c + β·ln A con la amplitud CRUDA del frame.
  Generaliza mejor a otra superficie (NLL cercana al oráculo) pero con errores
  por caso de hasta ±40 %. Ver ``analysis/model_selection.py``.

``noise_map`` acepta cualquiera de los dos en ``model``.

El régimen de cada píxel se infiere del cociente amplitude / norm_amplitude
(≈2.5 exposición larga, ≈0.06 corta; umbral 0.5). Con un solo frame coincide en
~99 % de los píxeles con la mediana de 60 frames (``analysis/runtime_check.py``).

Alcance: esta cámara (O3D303, 45/2266 µs), 0.5–1.8 m. Predice ruido temporal, no
exactitud: no corrige sesgo, deriva térmica ni el piso de planitud.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

SHORT_RATIO_THRESHOLD = 0.5


def _floors(plane_summary: Path | None, default: tuple[float, float]) -> tuple[float, float]:
    if plane_summary is None:
        return default
    import pandas as pd
    s = pd.read_csv(plane_summary)
    f = s[s.N == s.N.max()].groupby("regime").rmse_mean.mean()
    return float(f["long"]), float(f["short"])


@dataclass(frozen=True)
class NoiseModel:
    """ln σ_r(d) = a_r + b_r·d por régimen de exposición (modelo del manuscrito)."""

    a_long: float
    b_long: float          # 1/m
    a_short: float
    b_short: float         # 1/m
    floor_long_mm: float   # piso de planitud tras promediar (plane_averaging, N = 3000)
    floor_short_mm: float
    d_min_mm: float = 500.0
    d_max_mm: float = 1800.0

    @classmethod
    def from_json(cls, numbers: Path, plane_summary: Path | None = None) -> "NoiseModel":
        """Coeficientes desde ``data/derived/paper_numbers.json`` (y pisos desde el resumen del plano)."""
        m = json.loads(Path(numbers).read_text(encoding="utf-8"))["sigma_model"]
        fl, fs = _floors(plane_summary, (DEFAULT_MODEL.floor_long_mm, DEFAULT_MODEL.floor_short_mm))
        return cls(m["long"]["a"], m["long"]["b_per_m"], m["short"]["a"], m["short"]["b_per_m"], fl, fs)

    def sigma(self, distance_mm, short) -> np.ndarray:
        """σ temporal esperado (mm) para una distancia y un régimen (escalares o arreglos)."""
        d = np.asarray(distance_mm, dtype=np.float64) / 1000.0
        short = np.asarray(short, dtype=bool)
        a = np.where(short, self.a_short, self.a_long)
        b = np.where(short, self.b_short, self.b_long)
        return np.exp(a + b * d)


@dataclass(frozen=True)
class AmplitudeNoiseModel:
    """σ = exp(ln_c + β·ln A), A = amplitud cruda acotada a [amp_min, amp_max]."""

    ln_c: float
    beta: float
    floor_long_mm: float
    floor_short_mm: float
    amp_min: float = 1.0
    amp_max: float = 1e5

    @classmethod
    def from_json(cls, model_json: Path, plane_summary: Path | None = None) -> "AmplitudeNoiseModel":
        """Coeficientes desde ``data/derived/amplitude_model.json``."""
        fit = json.loads(Path(model_json).read_text(encoding="utf-8"))["fit"]
        lo, hi = fit["amp_range_p0p5_p99p5"]
        fl, fs = _floors(plane_summary, (DEFAULT_MODEL.floor_long_mm, DEFAULT_MODEL.floor_short_mm))
        return cls(fit["ln_c"], fit["beta"], fl, fs, amp_min=lo, amp_max=hi)

    def sigma(self, amplitude, clip_to_range: bool = True) -> np.ndarray:
        a = np.asarray(amplitude, dtype=np.float64)
        a = np.clip(a, self.amp_min, self.amp_max) if clip_to_range else np.maximum(a, 1.0)
        return np.exp(self.ln_c + self.beta * np.log(a))


# Valores del manuscrito (data/derived/paper_numbers.json y plane_averaging_summary.csv, 2026-11-06).
DEFAULT_MODEL = NoiseModel(a_long=0.75289, b_long=0.70869, a_short=2.00215, b_short=1.50960,
                           floor_long_mm=2.39, floor_short_mm=4.10)
# data/derived/amplitude_model.json (2026-11-11).
AMPLITUDE_MODEL = AmplitudeNoiseModel(ln_c=5.83827, beta=-0.51254, floor_long_mm=2.39, floor_short_mm=4.10,
                                      amp_min=65.0, amp_max=3367.0)


def classify_exposure(amplitude: np.ndarray, norm_amplitude: np.ndarray) -> np.ndarray:
    """True donde el píxel usó la exposición corta."""
    a = np.asarray(amplitude, dtype=np.float32)
    an = np.asarray(norm_amplitude, dtype=np.float32)
    return a < SHORT_RATIO_THRESHOLD * np.maximum(an, 1e-6)


def noise_map(amplitude: np.ndarray, norm_amplitude: np.ndarray, z_mm: np.ndarray, *,
              confidence: np.ndarray | None = None, model: NoiseModel | AmplitudeNoiseModel = DEFAULT_MODEL,
              clip_to_range: bool = True) -> tuple[np.ndarray, np.ndarray]:
    """σ temporal predicho por píxel (mm) y máscara de exposición corta, para UN frame.

    Píxeles inválidos (``confidence & 1``) o con z <= 0 quedan en NaN. Con
    ``clip_to_range`` la distancia (o la amplitud) se limita al rango
    caracterizado para no extrapolar.
    """
    short = classify_exposure(amplitude, norm_amplitude)
    z = np.asarray(z_mm, dtype=np.float32)
    if isinstance(model, AmplitudeNoiseModel):
        sigma = model.sigma(amplitude, clip_to_range=clip_to_range).astype(np.float32)
    else:
        d = np.clip(z, model.d_min_mm, model.d_max_mm) if clip_to_range else z
        sigma = model.sigma(d, short).astype(np.float32)
    invalid = z <= 0
    if confidence is not None:
        invalid |= (np.asarray(confidence) & 1).astype(bool)
    sigma[invalid] = np.nan
    return sigma, short


def expected_after_averaging(sigma_mm, n_frames, short, model: NoiseModel = DEFAULT_MODEL) -> np.ndarray:
    """Error esperado tras promediar N frames: sqrt(σ²/N + piso²) (el piso no baja al promediar)."""
    floor = np.where(np.asarray(short, dtype=bool), model.floor_short_mm, model.floor_long_mm)
    return np.sqrt(np.asarray(sigma_mm, dtype=np.float64) ** 2 / np.asarray(n_frames) + floor ** 2)


def frames_needed(sigma_mm, target_mm, short, model: NoiseModel = DEFAULT_MODEL) -> np.ndarray:
    """Frames a promediar para llegar a ``target_mm``; ``inf`` si el objetivo está bajo el piso."""
    floor = np.where(np.asarray(short, dtype=bool), model.floor_short_mm, model.floor_long_mm)
    target = np.asarray(target_mm, dtype=np.float64)
    gap = target ** 2 - floor ** 2
    with np.errstate(divide="ignore", invalid="ignore"):
        n = np.ceil(np.asarray(sigma_mm, dtype=np.float64) ** 2 / gap)
    return np.where(gap > 0, np.maximum(n, 1), np.inf)
