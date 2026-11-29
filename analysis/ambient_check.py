"""Chequeo rápido de luz ambiente con los primeros frames de una toma TERMINADA.

Uso (desde SSD/):  python -m analysis.ambient_check T02 [n_frames]

NUNCA correr mientras la cámara graba: en Windows, abrir frames.h5 para leer bloquea
la escritura y aborta la adquisición (le pasó a T02 el 2026-11-29). El script se niega
si la sesión no ha escrito quality_report.json, que sólo existe al terminar.

Calcula
σ temporal por píxel en la ROI de pared (con tendencia lineal quitada para no
confundir la deriva térmica con ruido) y lo compara con el σ que predice el modelo
físico P1, ajustado con C01–C05. Una razón medido/predicho ≈ 1 significa que la luz
ambiente es la misma que en las campañas de ajuste; si la luz agregara infrarrojo,
el ruido subiría y la razón quedaría claramente por encima de 1.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import h5py
import numpy as np
import torch

from itof_acquisition.config import PROTOCOL
from itof_acquisition.planner import measurement_path

from .gpu import DEVICE, classify
from .physical_model import model_sigma
from .quicklook import Window

ROOT = Path(__file__).resolve().parents[1]


def main(mid: str, n_max: int = 300) -> None:
    path = measurement_path(ROOT / "data", PROTOCOL[mid]) / "rep_01" / "frames.h5"
    if not (path.parent / "quality_report.json").exists():
        sys.exit("La sesión sigue grabando (no hay quality_report.json). No se abre el archivo: "
                 "leerlo ahora abortaría la adquisición.")
    with h5py.File(path, "r") as f:
        n = min(int(f["session/committed_frames"][()]), n_max)
        if n < 60:
            sys.exit(f"Sólo hay {n} frames escritos; espere unos segundos más.")
        H, W = f["frames/z"].shape[1:]
        r, c = Window().slices(H, W)
        z = torch.from_numpy(f["frames/z"][:n, r, c].astype(np.float32)).to(DEVICE)
        conf = torch.from_numpy(f["frames/confidence"][:n, r, c]).to(DEVICE)
        a = torch.from_numpy(f["frames/amplitude"][:n, r, c].astype(np.float32)).to(DEVICE)
        an = torch.from_numpy(f["frames/norm_amplitude"][:n, r, c].astype(np.float32)).to(DEVICE)
    bad = ((conf & 1) == 1) | (z <= 0)
    good = ~bad.any(0)
    # quitar tendencia lineal por píxel (la cámara se está calentando)
    t = torch.arange(n, dtype=torch.float32, device=DEVICE)
    t = (t - t.mean()) / t.std()
    zc = z - z.mean(0)
    slope = (zc * t[:, None, None]).mean(0)
    e = zc - slope * t[:, None, None]
    sd = e.std(0)
    amp = a.median(0).values
    short = classify(amp, an.median(0).values)
    P1 = json.loads((ROOT / "data/derived/physical_model.json").read_text(encoding="utf-8"))["fits"]["P1"]["params"]
    prm = {k: torch.tensor(v, dtype=torch.float64) for k, v in P1.items()}
    print(f"{mid}: {n} frames, ROI {int(good.sum())} píxeles válidos, "
          f"inválidos {100 * bad.float().mean():.2f} %")
    for s, name in ((0, "larga"), (1, "corta")):
        m = good & (short == bool(s)) & (amp > 0)
        if m.sum() < 200:
            continue
        A = amp[m].double()
        pred = model_sigma(prm, torch.log(A), torch.full_like(A, s), torch.zeros_like(A), "P1")
        ratio = (sd[m].double() / pred)
        print(f"  exposición {name}: {int(m.sum())} px, amplitud mediana {float(A.median()):.0f}, "
              f"σ mediano {float(sd[m].median()):.2f} mm, medido/predicho {float(ratio.median()):.2f} "
              f"(p10–p90 {float(ratio.quantile(0.1)):.2f}–{float(ratio.quantile(0.9)):.2f})")
    print("Referencia (V03, T01): larga ≈ 0.88, corta ≈ 1.0. "
          "Hasta +15 % sobre eso: misma luz que C/V · +15–30 %: algo de IR extra · >+30 %: la luz sí afecta")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "T02", int(sys.argv[2]) if len(sys.argv) > 2 else 300)
