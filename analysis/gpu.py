"""Utilidades de GPU (PyTorch/CUDA) para los análisis por píxel.

La lectura HDF5 sigue en CPU, pero se solapa con el cómputo con un hilo de
prelectura (``prefetch``); todo lo demás (errores temporales, σ de los modelos,
acumuladores de NLL, ecuaciones normales de los ajustes) corre en la GPU.
Si no hay CUDA, cae a CPU con el mismo código.
"""

from __future__ import annotations

import math
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Callable, Iterable, Iterator

import h5py
import numpy as np
import torch

from itof_acquisition.noise_model import (AMPLITUDE_MODEL, DEFAULT_MODEL, SHORT_RATIO_THRESHOLD,
                                         AmplitudeNoiseModel, NoiseModel)

from .quicklook import Window

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
LN2PI = math.log(2 * math.pi)


def read_session(path: Path, step: int = 1, window: Window | None = Window()) -> dict[str, np.ndarray]:
    """Lee z, amplitude, norm_amplitude y confidence de la ROI (``window=None``: imagen completa)."""
    with h5py.File(Path(path) / "frames.h5", "r") as f:
        n = int(f["session/committed_frames"][()])
        H, W = f["frames/z"].shape[1:]
        r, c = window.slices(H, W) if window is not None else (slice(0, H), slice(0, W))
        out = {k: f[f"frames/{k}"][0:n:step, r, c] for k in ("z", "amplitude", "norm_amplitude", "confidence")}
    yy, xx = np.mgrid[r, c]
    out["rho2"] = (((yy - H / 2) ** 2 + (xx - W / 2) ** 2) / ((H / 2) ** 2 + (W / 2) ** 2)).astype(np.float32)
    return out


def to_gpu(raw: dict[str, np.ndarray]) -> dict[str, torch.Tensor]:
    """Sube a la GPU, enmascara inválidos y calcula el error temporal e (insesgado)."""
    g = {k: torch.from_numpy(np.ascontiguousarray(v)).to(DEVICE, non_blocking=True) for k, v in raw.items()}
    z = g["z"].float()
    z[((g["confidence"] & 1) == 1) | (z <= 0)] = float("nan")
    k = z.shape[0]
    e = (z - torch.nanmean(z, 0)) * math.sqrt(k / (k - 1))
    return {"z": z, "a": g["amplitude"].float(), "an": g["norm_amplitude"].float(), "e": e, "rho2": g["rho2"]}


def prefetch(paths: Iterable[Path], step: int = 1, workers: int = 2, window: Window | None = Window()
             ) -> Iterator[tuple[Path, dict[str, torch.Tensor]]]:
    """Itera sesiones ya en GPU; la siguiente se lee del disco mientras se procesa la actual."""
    paths = list(paths)
    with ThreadPoolExecutor(workers) as pool:
        futures = [pool.submit(read_session, p, step, window) for p in paths[:workers]]
        for i, p in enumerate(paths):
            raw = futures[i].result()
            if i + workers < len(paths):
                futures.append(pool.submit(read_session, paths[i + workers], step, window))
            yield p, to_gpu(raw)


def classify(a: torch.Tensor, an: torch.Tensor) -> torch.Tensor:
    return a < SHORT_RATIO_THRESHOLD * torch.clamp(an, min=1e-6)


def sigma_amplitude(a, z, model: AmplitudeNoiseModel = AMPLITUDE_MODEL) -> torch.Tensor:
    """Equivalente en torch de ``noise_map``: σ = exp(ln_c + β·ln A), A acotada al rango caracterizado."""
    s = torch.exp(model.ln_c + model.beta * torch.log(torch.clamp(a, model.amp_min, model.amp_max)))
    return torch.where(torch.isfinite(z), s, torch.full_like(s, float("nan")))


def sigma_distance_regime(a, an, z, model: NoiseModel = DEFAULT_MODEL) -> torch.Tensor:
    """Equivalente en torch de ``noise_map`` con el modelo del manuscrito (régimen por frame)."""
    short = classify(a, an)
    d = torch.clamp(z, model.d_min_mm, model.d_max_mm) / 1000.0
    s = torch.exp(torch.where(short, model.a_short, model.a_long) + torch.where(short, model.b_short, model.b_long) * d)
    return torch.where(torch.isfinite(z), s, torch.full_like(s, float("nan")))


class NLL:
    """Acumulador de NLL gaussiana en float64 sobre la GPU."""

    def __init__(self):
        self.n = 0
        self.log_var = torch.zeros((), dtype=torch.float64, device=DEVICE)
        self.z2 = torch.zeros((), dtype=torch.float64, device=DEVICE)

    def add(self, e: torch.Tensor, sigma: torch.Tensor) -> None:
        sigma = sigma.expand_as(e)
        ok = torch.isfinite(e) & torch.isfinite(sigma) & (sigma > 0)
        e, s2 = e[ok].double(), sigma[ok].double() ** 2
        self.n += int(e.numel())
        self.log_var += torch.log(s2).sum()
        self.z2 += (e ** 2 / s2).sum()

    def result(self) -> dict:
        mean_z2 = float(self.z2) / self.n
        nll = 0.5 * LN2PI + 0.5 * float(self.log_var) / self.n + 0.5 * mean_z2
        return {"n": self.n, "nll_nats": nll, "nll_bits": nll / math.log(2), "normalized_sd": math.sqrt(mean_z2)}


class NormalEq:
    """Mínimos cuadrados por acumulación de XᵀX y Xᵀy en la GPU (float64)."""

    def __init__(self, p: int):
        self.xtx = torch.zeros(p, p, dtype=torch.float64, device=DEVICE)
        self.xty = torch.zeros(p, dtype=torch.float64, device=DEVICE)

    def add(self, X: torch.Tensor, y: torch.Tensor) -> None:
        X, y = X.double(), y.double()
        self.xtx += X.T @ X
        self.xty += X.T @ y

    def solve(self) -> torch.Tensor:
        return torch.linalg.solve(self.xtx, self.xty)


def describe() -> str:
    if DEVICE.type == "cuda":
        return f"GPU {torch.cuda.get_device_name(0)}"
    return "CPU (sin CUDA)"


sigma_ours = sigma_distance_regime   # alias usado por nll_amplitude y table_test
