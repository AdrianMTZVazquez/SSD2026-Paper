"""Generalización a otra superficie: la mesa negra al fondo de cada frame (GPU).

Uso (desde SSD/):  python -m analysis.table_test

Los modelos se ajustaron sólo con píxeles de PARED (ROI central de C01–C05).
Aquí se evalúan en la mesa (otro material, otro ángulo, amplitud 3–5× menor) y,
como control, en la pared de las mismas sesiones de validación.

Máscara de mesa: filas >= 200 y profundidad mediana al menos 25 mm delante de la
pared (mediana de la ROI). Escribe data/derived/table_test.json.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import h5py
import numpy as np
import torch

from itof_acquisition.config import PROTOCOL

from .gpu import DEVICE, NLL, describe, sigma_ours
from .nll_amplitude import sessions, sigma_amp
from .quicklook import Window

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "derived" / "table_test.json"
REPS = 10


def load_full(path: Path):
    with h5py.File(path / "frames.h5", "r") as f:
        n = int(f["session/committed_frames"][()])
        g = {k: torch.from_numpy(f[f"frames/{k}"][:n]).to(DEVICE)
             for k in ("z", "amplitude", "norm_amplitude", "confidence")}
    z = g["z"].float()
    z[((g["confidence"] & 1) == 1) | (z <= 0)] = float("nan")
    k = z.shape[0]
    e = (z - torch.nanmean(z, 0)) * math.sqrt(k / (k - 1))
    H, W = z.shape[1:]
    yy, xx = torch.meshgrid(torch.arange(H, device=DEVICE), torch.arange(W, device=DEVICE), indexing="ij")
    rho2 = (((yy - H / 2) ** 2 + (xx - W / 2) ** 2) / ((H / 2) ** 2 + (W / 2) ** 2)).float()
    return z, g["amplitude"].float(), g["norm_amplitude"].float(), e, rho2


def main() -> None:
    print("cómputo en", describe(), flush=True)
    fit = json.loads((ROOT / "data" / "derived" / "nll_amplitude.json").read_text(encoding="utf-8"))
    fit = fit["fit_on_characterization"]
    models = ("amp", "namp", "ours", "oracle")
    res = {}
    for mid in ("V01", "V02", "V03", "V04"):
        acc = {reg: {m: NLL() for m in models} for reg in ("table", "wall")}
        amp_med = {"table": [], "wall": []}
        for p in sessions((mid,))[:REPS]:
            z, a, an, e, rho2 = load_full(p)
            H, W = z.shape[1:]
            zmed = torch.nanmedian(z, 0).values
            r, c = Window().slices(H, W)
            wall = torch.zeros_like(zmed, dtype=torch.bool)
            wall[r, c] = True
            zwall = torch.nanmedian(zmed[r, c])
            rows = torch.arange(H, device=DEVICE)[:, None].expand(H, W)
            table = (rows >= 200) & (zmed < zwall - 25) & torch.isfinite(zmed)
            sig = {k: sigma_amp(k, torch.tensor(fit[k]["coef"], device=DEVICE), fit[k]["log_scale"], a, an, rho2)
                   for k in ("amp", "namp")}
            sig["ours"] = sigma_ours(a, an, z)
            m = torch.isfinite(e)
            sig["oracle"] = torch.sqrt(torch.where(m, e, 0.0).pow(2).sum(0) / m.sum(0))[None]
            for reg, mask in (("table", table), ("wall", wall)):
                amp_med[reg].append(float(torch.nanmedian(a[:, mask])))
                for mm in models:
                    acc[reg][mm].add(e[:, mask], sig[mm].expand_as(e)[:, mask])
        res[mid] = {reg: {"median_amplitude": float(np.median(amp_med[reg])),
                          **{mm: acc[reg][mm].result() for mm in models}} for reg in acc}
        print(mid, {reg: {mm: f"{res[mid][reg][mm]['nll_bits']:.2f}/{res[mid][reg][mm]['normalized_sd']:.2f}"
                          for mm in models} | {"A": round(res[mid][reg]['median_amplitude'])} for reg in acc}, flush=True)
    OUT.write_text(json.dumps({"device": describe(), "reps_per_case": REPS, "results": res}, indent=2),
                   encoding="utf-8")


if __name__ == "__main__":
    main()
