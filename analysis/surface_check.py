"""Generalización a una superficie no vista: tela (S01 1100 mm, S02 700 mm) vs pared (L06).

Uso (desde SSD/):  python -m analysis.surface_check [ID ...]   (por defecto L06 S01 S02)

Por cada repetición: σ temporal por píxel en la ROI (tendencia lineal quitada), razón
medido/predicho contra el modelo P1 ajustado con C01–C05 (solo pared), y sesgo Z−GT.
Guarda data/derived/surface_check.csv.
"""

from __future__ import annotations

import csv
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


def rep_stats(path: Path, gt: float, prm: dict) -> list[dict]:
    with h5py.File(path, "r") as f:
        n = int(f["session/committed_frames"][()])
        H, W = f["frames/z"].shape[1:]
        r, c = Window().slices(H, W)
        z = torch.from_numpy(f["frames/z"][:n, r, c].astype(np.float32)).to(DEVICE)
        conf = torch.from_numpy(f["frames/confidence"][:n, r, c]).to(DEVICE)
        a = torch.from_numpy(f["frames/amplitude"][:n, r, c].astype(np.float32)).to(DEVICE)
        an = torch.from_numpy(f["frames/norm_amplitude"][:n, r, c].astype(np.float32)).to(DEVICE)
    bad = ((conf & 1) == 1) | (z <= 0)
    good = ~bad.any(0)
    t = torch.arange(n, dtype=torch.float32, device=DEVICE)
    t = (t - t.mean()) / t.std()
    zc = z - z.mean(0)
    e = zc - (zc * t[:, None, None]).mean(0) * t[:, None, None]
    sd = e.std(0)
    amp = a.median(0).values
    short = classify(amp, an.median(0).values)
    zmed = z.median(0).values
    out = []
    for s, name in ((0, "larga"), (1, "corta")):
        m = good & (short == bool(s)) & (amp > 0)
        k = int(m.sum())
        if k < 100:
            out.append({"exp": name, "px": k})
            continue
        A = amp[m].double()
        pred = model_sigma(prm, torch.log(A), torch.full_like(A, s), torch.zeros_like(A), "P1")
        ratio = sd[m].double() / pred
        out.append({
            "exp": name, "px": k,
            "amp_med": float(A.median()),
            "sigma_med_mm": float(sd[m].median()),
            "ratio_med": float(ratio.median()),
            "ratio_p10": float(ratio.quantile(0.1)),
            "ratio_p90": float(ratio.quantile(0.9)),
            "bias_mm": float(zmed[m].median()) - gt,
        })
    m = good & (amp > 0)
    out.append({"exp": "todos", "px": int(m.sum()),
                "short_frac": float((short & m).sum() / m.sum()),
                "sigma_med_mm": float(sd[m].median()),
                "sigma_rms_mm": float((sd[m] ** 2).mean().sqrt())})
    out.append({"exp": "inválidos_%", "px": round(100 * float(bad.float().mean()), 3)})
    return out


def main(ids: list[str]) -> None:
    P1 = json.loads((ROOT / "data/derived/physical_model.json").read_text(encoding="utf-8"))["fits"]["P1"]["params"]
    prm = {k: torch.tensor(v, dtype=torch.float64) for k, v in P1.items()}
    rows = []
    for mid in ids:
        spec = PROTOCOL[mid]
        base = measurement_path(ROOT / "data", spec)
        for rep in sorted(base.glob("rep_*/frames.h5")):
            for d in rep_stats(rep, spec.nominal_distance_mm, prm):
                d = {"id": mid, "rep": rep.parent.name, "gt_mm": spec.nominal_distance_mm, **d}
                rows.append(d)
                if "ratio_med" in d:
                    print(f"{mid} {d['rep']} {d['exp']:5s} px {d['px']:5d} amp {d['amp_med']:6.0f} "
                          f"σ {d['sigma_med_mm']:6.2f} mm  med/pred {d['ratio_med']:.2f} "
                          f"({d['ratio_p10']:.2f}–{d['ratio_p90']:.2f})  sesgo {d['bias_mm']:+6.1f} mm")
                elif d["exp"] == "todos":
                    print(f"{mid} {d['rep']} todos px {d['px']} corta {100 * d['short_frac']:.1f} % "
                          f"σ mediano {d['sigma_med_mm']:.2f} mm, σ rms {d['sigma_rms_mm']:.2f} mm")
                elif d["exp"] == "inválidos_%":
                    print(f"{mid} {d['rep']} inválidos {d['px']} %")
                else:
                    print(f"{mid} {d['rep']} {d['exp']:5s} px {d['px']} (muy pocos)")
    keys = sorted({k for r in rows for k in r}, key=lambda k: list(rows[0]).index(k) if k in rows[0] else 99)
    out = ROOT / "data/derived/surface_check.csv"
    with out.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    print(f"-> {out}")


if __name__ == "__main__":
    main(sys.argv[1:] or ["L06", "S01", "S02"])
