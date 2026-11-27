"""Histograma del error temporal crudo vs normalizado por el modelo (validación).

Uso (desde SSD/):  python -m analysis.error_histogram

Para cada sesión de V01–V04 (todas, 120 frames) y cada píxel válido de la ROI:

    e_raw  = (z - media temporal del píxel) * sqrt(N / (N - 1))        [mm]
    e_norm = e_raw / σ_pred                                             [adimensional]

con σ_pred de ``noise_map`` usando la exposición y la z de ESE frame. Si el
modelo está calibrado, e_norm ~ N(0, 1). Los histogramas se acumulan (no se
guardan los ~770 M valores).

Escribe:
    manuscript/figures/fig_error_histogram.pdf
    data/derived/error_histogram.json
"""

from __future__ import annotations

import json
from pathlib import Path

import h5py
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from itof_acquisition.config import PROTOCOL  # noqa: E402
from itof_acquisition.noise_model import noise_map  # noqa: E402
from itof_acquisition.planner import measurement_path  # noqa: E402

from .paper_figures import C_LONG, C_SHORT, COL_W, FIG, INK2  # noqa: E402
from .quicklook import Window  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "derived" / "error_histogram.json"
RAW_BINS = np.linspace(-250, 250, 501)
NORM_BINS = np.linspace(-6, 6, 241)


class Acc:
    """Histograma y momentos acumulados."""

    def __init__(self, bins: np.ndarray):
        self.bins, self.h = bins, np.zeros(len(bins) - 1)
        self.n = self.s1 = self.s2 = self.s4 = 0.0
        self.within = {1: 0.0, 2: 0.0, 3: 0.0}

    def add(self, x: np.ndarray, unit: float = 1.0) -> None:
        x = x[np.isfinite(x)].astype(np.float64)
        self.h += np.histogram(x, self.bins)[0]
        self.n += x.size
        self.s1 += x.sum()
        self.s2 += (x ** 2).sum()
        self.s4 += (x ** 4).sum()
        for k in self.within:
            self.within[k] += (np.abs(x) <= k * unit).sum()

    def stats(self) -> dict:
        var = self.s2 / self.n - (self.s1 / self.n) ** 2
        return {"n": int(self.n), "mean": self.s1 / self.n, "sd": float(np.sqrt(var)),
                "excess_kurtosis": float(self.s4 / self.n / var ** 2 - 3),
                **{f"within_{k}": float(v / self.n) for k, v in self.within.items()}}


def main() -> None:
    win = Window()
    raw = {"long": Acc(RAW_BINS), "short": Acc(RAW_BINS), "all": Acc(RAW_BINS)}
    norm = {"long": Acc(NORM_BINS), "short": Acc(NORM_BINS), "all": Acc(NORM_BINS)}
    per_case: dict[str, Acc] = {}
    for mid in ("V01", "V02", "V03", "V04"):
        base = measurement_path(ROOT / "data", PROTOCOL[mid])
        for rep in range(1, PROTOCOL[mid].repetitions + 1):
            with h5py.File(base / f"rep_{rep:02d}" / "frames.h5", "r") as f:
                n = int(f["session/committed_frames"][()])
                H, W = f["frames/z"].shape[1:]
                r, c = win.slices(H, W)
                z = f["frames/z"][:n, r, c].astype(np.float32)
                a = f["frames/amplitude"][:n, r, c].astype(np.float32)
                an = f["frames/norm_amplitude"][:n, r, c].astype(np.float32)
                conf = f["frames/confidence"][:n, r, c]
            sigma, short = noise_map(a, an, z, confidence=conf)
            z[np.isnan(sigma)] = np.nan
            e = (z - np.nanmean(z, axis=0)) * np.sqrt(n / (n - 1))
            en = e / sigma
            for reg, m in (("long", ~short), ("short", short)):
                raw[reg].add(e[m])
                norm[reg].add(en[m])
                key = f"{mid}_{reg}"
                per_case.setdefault(key, Acc(NORM_BINS)).add(en[m])
            raw["all"].add(e)
            norm["all"].add(en)
        print(f"  {mid} listo", flush=True)

    out = {"raw": {k: v.stats() for k, v in raw.items()},
           "normalized": {k: v.stats() for k, v in norm.items()},
           "normalized_by_case": {k: v.stats() for k, v in per_case.items() if v.n > 0},
           "gaussian_reference": {"within_1": 0.6827, "within_2": 0.9545, "within_3": 0.9973}}
    # en mm, "within_k" del error crudo usa k mm; no tiene sentido como cobertura: se elimina
    for k in out["raw"]:
        for j in (1, 2, 3):
            out["raw"][k].pop(f"within_{j}")
    OUT.write_text(json.dumps(out, indent=2), encoding="utf-8")

    fig, ax = plt.subplots(1, 2, figsize=(COL_W, 1.95))
    centers = 0.5 * (RAW_BINS[1:] + RAW_BINS[:-1])
    width = RAW_BINS[1] - RAW_BINS[0]
    tot = raw["all"].n
    for reg, color, label in (("long", C_LONG, "long"), ("short", C_SHORT, "short")):
        ax[0].step(centers, raw[reg].h / (tot * width), where="mid", color=color, lw=0.9, label=label)
    ax[0].step(centers, raw["all"].h / (tot * width), where="mid", color=INK2, lw=0.9, ls=(0, (3, 2)), label="all")
    ax[0].set_yscale("log")
    ax[0].set_ylim(1e-6, 0.2)
    ax[0].set_xlim(-200, 200)
    ax[0].set_xlabel("Raw error (mm)")
    ax[0].set_ylabel("Density")
    ax[0].set_title("(a) Raw", fontsize=7.5)
    ax[0].legend(frameon=False, fontsize=6, loc="upper right", handlelength=1.2)

    nc = 0.5 * (NORM_BINS[1:] + NORM_BINS[:-1])
    nw = NORM_BINS[1] - NORM_BINS[0]
    ax[1].step(nc, norm["all"].h / (norm["all"].n * nw), where="mid", color=INK2, lw=0.9, label="all pixels")
    g = np.exp(-0.5 * nc ** 2) / np.sqrt(2 * np.pi)
    ax[1].plot(nc, g, color="#1baf7a", lw=1.0, ls=(0, (3, 2)), label="N(0, 1)")
    ax[1].set_yscale("log")
    ax[1].set_ylim(1e-6, 1)
    ax[1].set_xlim(-6, 6)
    ax[1].set_xlabel("Error / predicted noise")
    ax[1].set_title("(b) Normalized by the model", fontsize=7.5)
    ax[1].legend(frameon=False, fontsize=6, loc="lower center", handlelength=1.6)
    fig.tight_layout(w_pad=0.8)
    fig.savefig(FIG / "fig_error_histogram.pdf")
    plt.close(fig)
    print(json.dumps(out, indent=1, default=lambda x: round(float(x), 4)))


if __name__ == "__main__":
    main()
