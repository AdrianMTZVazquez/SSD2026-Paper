"""Entropía cruzada (NLL gaussiana) del error temporal bajo distintos modelos de ruido.

Uso (desde SSD/):  python -m analysis.nll_comparison

Todos los modelos se ajustan SOLO con caracterización (C01–C05) y se evalúan en
las 200 sesiones de validación (V01–V04), ROI central, todos los frames:

    global          un σ para todos los píxeles (RMS del error en C)
    distance        ln σ(d) = a + b·d ajustado al RMS de cada sesión C, sin separar exposiciones
    ours_fixed      modelo por régimen, régimen fijo por píxel (mediana de 60 frames)
    ours            modelo por régimen, régimen de cada frame (noise_map)
    oracle          σ empírico de cada píxel en la misma sesión (cota inferior, dentro de muestra)

NLL por muestra = 0.5·ln(2πσ²) + e²/(2σ²). La ganancia de información frente a
un modelo es (NLL_modelo - NLL_ours) / ln 2 bits por muestra.

Escribe data/derived/nll_comparison.json y manuscript/tables/tab_nll.tex.
"""

from __future__ import annotations

import json
from pathlib import Path

import h5py
import numpy as np

from itof_acquisition.config import PROTOCOL
from itof_acquisition.noise_model import classify_exposure, noise_map
from itof_acquisition.planner import measurement_path

from .quicklook import Window

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "derived" / "nll_comparison.json"
TEX = ROOT / "manuscript" / "tables" / "tab_nll.tex"
LN2PI = np.log(2 * np.pi)


def load(path: Path, step: int = 1):
    win = Window()
    with h5py.File(path / "frames.h5", "r") as f:
        n = int(f["session/committed_frames"][()])
        H, W = f["frames/z"].shape[1:]
        r, c = win.slices(H, W)
        z = f["frames/z"][0:n:step, r, c].astype(np.float32)
        a = f["frames/amplitude"][0:n:step, r, c].astype(np.float32)
        an = f["frames/norm_amplitude"][0:n:step, r, c].astype(np.float32)
        conf = f["frames/confidence"][0:n:step, r, c]
    z[((conf & 1) == 1) | (z <= 0)] = np.nan
    k = z.shape[0]
    e = (z - np.nanmean(z, axis=0)) * np.sqrt(k / (k - 1))
    return z, a, an, e


def fit_baselines() -> dict:
    """σ global y σ(d) sin régimen, desde C01–C05 (RMS del error en la ROI)."""
    d, ms = [], []
    for mid in ("C01", "C02", "C03", "C04", "C05"):
        spec = PROTOCOL[mid]
        for rep in range(1, spec.repetitions + 1):
            _, _, _, e = load(measurement_path(ROOT / "data", spec) / f"rep_{rep:02d}", step=5)
            d.append(spec.nominal_distance_mm / 1000)
            ms.append(float(np.nanmean(e ** 2)))
    d, ms = np.array(d), np.array(ms)
    b, a = np.polyfit(d, 0.5 * np.log(ms), 1)
    return {"global_sigma_mm": float(np.sqrt(ms.mean())), "distance_a": float(a), "distance_b": float(b)}


class NLL:
    def __init__(self):
        self.n = self.log_var = self.z2 = 0.0

    def add(self, e: np.ndarray, sigma: np.ndarray) -> None:
        sigma = np.broadcast_to(sigma, e.shape)
        ok = np.isfinite(e) & np.isfinite(sigma) & (sigma > 0)
        e, s2 = e[ok].astype(np.float64), sigma[ok].astype(np.float64) ** 2
        self.n += e.size
        self.log_var += np.log(s2).sum()
        self.z2 += (e ** 2 / s2).sum()

    def result(self) -> dict:
        mean_z2 = self.z2 / self.n
        nll = 0.5 * LN2PI + 0.5 * self.log_var / self.n + 0.5 * mean_z2
        return {"n": int(self.n), "nll_nats": float(nll), "nll_bits": float(nll / np.log(2)),
                "normalized_sd": float(np.sqrt(mean_z2))}


def main() -> None:
    base = fit_baselines()
    print("baselines (C):", base, flush=True)
    models = ("global", "distance", "ours_fixed", "ours", "oracle")
    acc = {m: NLL() for m in models}
    by_case = {}
    for mid in ("V01", "V02", "V03", "V04"):
        spec = PROTOCOL[mid]
        case = {m: NLL() for m in models}
        for rep in range(1, spec.repetitions + 1):
            z, a, an, e = load(measurement_path(ROOT / "data", spec) / f"rep_{rep:02d}")
            sig_ours, _ = noise_map(a, an, z)
            lab = classify_exposure(np.median(a[:60], 0), np.median(an[:60], 0))
            sig_fixed, _ = noise_map(np.where(lab, 0.0, 1.0)[None].repeat(len(z), 0),
                                     np.ones_like(a), z)               # régimen fijo por píxel
            sig_dist = np.exp(base["distance_a"] + base["distance_b"] * np.clip(z, 500, 1800) / 1000)
            sig_oracle = np.nanstd(e, axis=0, ddof=0)[None]
            sigmas = {"global": np.float32(base["global_sigma_mm"]), "distance": sig_dist,
                      "ours_fixed": sig_fixed, "ours": sig_ours, "oracle": sig_oracle}
            for m in models:
                acc[m].add(e, sigmas[m])
                case[m].add(e, sigmas[m])
        by_case[mid] = {m: case[m].result() for m in models}
        print(f"  {mid}: " + ", ".join(f"{m} {by_case[mid][m]['nll_bits']:.3f}" for m in models), flush=True)

    res = {m: acc[m].result() for m in models}
    for m in models:
        res[m]["gain_of_ours_bits"] = float(res[m]["nll_bits"] - res["ours"]["nll_bits"])
    out = {"baselines_fit_on_characterization": base, "validation": res, "by_case": by_case}
    OUT.write_text(json.dumps(out, indent=2), encoding="utf-8")

    names = {"global": "Single global noise", "distance": "Distance only, no regimes",
             "ours_fixed": "Proposed, regime per pixel", "ours": "Proposed, regime per frame",
             "oracle": "Empirical per pixel (in-sample)"}
    lines = [r"\begin{tabular}{@{}lccc@{}}", r"\toprule",
             r"Noise model & NLL $\downarrow$ & Gain & Norm.\ SD $\to 1$ \\", r"\midrule"]
    # el mejor se marca sólo entre modelos ajustados en caracterización (no el empírico in-sample)
    fitted = [m for m in models if m != "oracle"]
    best_nll = min(fitted, key=lambda m: res[m]["nll_bits"])
    best_sd = min(fitted, key=lambda m: abs(res[m]["normalized_sd"] - 1))
    bold = lambda txt, on: rf"\textbf{{{txt}}}" if on else txt
    for m in models:
        r = res[m]
        gain = "--" if m == "ours" else f"{r['gain_of_ours_bits']:+.2f}"
        if m == "oracle":
            lines.append(r"\midrule")
        nll = bold("%.2f" % r["nll_bits"], m == best_nll)
        sd = bold("%.2f" % r["normalized_sd"], m == best_sd)
        lines.append(f"{names[m]} & {nll} & {gain} & {sd} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    TEX.parent.mkdir(parents=True, exist_ok=True)
    TEX.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
