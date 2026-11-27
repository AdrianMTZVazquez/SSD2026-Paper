"""Modelo físico de ruido ajustado a las salidas estándar de la cámara (GPU).

Uso (desde SSD/):  python -m analysis.physical_model

Ruido de disparo de señal y fondo más un piso, en unidades de amplitud cruda::

    σ² = κ · (A + B) / A²  +  σ0²

κ (mm²·amplitud) convierte la carga en ruido de fase y es común a todo; B es el
fondo efectivo (luz ambiente + corriente oscura + lectura, en unidades de A) y
σ0 un piso. Variantes, todas ajustadas con píxeles de C01–C05 (mediana temporal
de A, SD temporal de z por píxel; mínimos cuadrados en ln σ):

    P0  B y σ0 por exposición                              (sólo pared de C)
    P1  P0 + un B distinto para la mesa, por exposición    (pared + mesa de C)
    P2  P0 + un κ distinto para la mesa (la mesa cambia la conversión, no el fondo)

Si P1 explica la mesa de V con errores pequeños y P2 no, la diferencia entre
superficies a igual amplitud se comporta como fondo y no como ganancia.
Evaluación en V01–V04 (10 sesiones por caso) por error del σ mediano por caso.

Escribe data/derived/physical_model.json.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import torch

from itof_acquisition.config import PROTOCOL
from itof_acquisition.planner import measurement_path

from .amplitude_model import table_mask
from .gpu import DEVICE, classify, describe, prefetch
from .quicklook import Window

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "derived" / "physical_model.json"
V_REPS = 10


def sessions(mids, reps=None):
    return [measurement_path(ROOT / "data", PROTOCOL[m]) / f"rep_{r:02d}"
            for m in mids for r in range(1, (reps or PROTOCOL[m].repetitions) + 1)]


def pixel_table(paths, step, tag):
    """Una fila por píxel y sesión: ln A, ln σ, exposición, superficie (0 pared, 1 mesa), caso."""
    rows = []
    for p, g in prefetch(paths, step=step, window=None):
        z, a, an, e = g["z"], g["a"], g["an"], g["e"]
        H, W = z.shape[1:]
        r, c = Window().slices(H, W)
        wall = torch.zeros(H, W, dtype=torch.bool, device=DEVICE)
        wall[r, c] = True
        tmask = table_mask(z, H, W)
        fin = torch.isfinite(e)
        sd = torch.sqrt(torch.where(fin, e, 0.0).pow(2).sum(0) / fin.sum(0))
        amp = torch.nanmedian(a, 0).values
        short = classify(amp, torch.nanmedian(an, 0).values)
        ok = torch.isfinite(sd) & (sd > 0) & (amp > 0)
        mid = p.parent.name.split("_")[0]
        for surf, m in ((0, wall & ok), (1, tmask & ok)):
            if m.sum() < 200:
                continue
            rows.append(torch.stack([torch.log(amp[m]), torch.log(sd[m]), short[m].float(),
                                     torch.full_like(amp[m], surf)], -1).cpu())
            rows[-1] = (rows[-1], mid)
        print(f"  {tag} {p.parent.name}/{p.name}", flush=True)
    return rows


def model_sigma(params, lnA, s, surf, variant):
    A = torch.exp(lnA)
    kappa = torch.exp(params["ln_kappa"]) * (torch.exp(params["ln_kappa_table"]) if variant == "P2" else 1.0) ** surf
    B = torch.where(s > 0, torch.exp(params["ln_B_short"]), torch.exp(params["ln_B_long"]))
    if variant == "P1":
        B = B * torch.where(s > 0, torch.exp(params["ln_Bt_short"]), torch.exp(params["ln_Bt_long"])) ** surf
    s0 = torch.where(s > 0, torch.exp(params["ln_s0_short"]), torch.exp(params["ln_s0_long"]))
    return torch.sqrt(kappa * (A + B) / A ** 2 + s0 ** 2)


def fit(X: torch.Tensor, variant: str) -> dict:
    lnA, y, s, surf = (X[:, i].to(DEVICE).double() for i in range(4))
    if variant == "P0":
        keep = surf == 0
        lnA, y, s, surf = lnA[keep], y[keep], s[keep], surf[keep]
    names = ["ln_kappa", "ln_B_long", "ln_B_short", "ln_s0_long", "ln_s0_short"]
    names += {"P1": ["ln_Bt_long", "ln_Bt_short"], "P2": ["ln_kappa_table"]}.get(variant, [])
    init = {"ln_kappa": 10.0, "ln_B_long": 6.0, "ln_B_short": 3.0, "ln_s0_long": 0.0, "ln_s0_short": 1.0}
    params = {n: torch.tensor(init.get(n, 0.0), dtype=torch.float64, device=DEVICE, requires_grad=True)
              for n in names}
    opt = torch.optim.Adam(params.values(), lr=0.05)
    for it in range(3000):
        loss = ((torch.log(model_sigma(params, lnA, s, surf, variant)) - y) ** 2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    lbfgs = torch.optim.LBFGS(params.values(), max_iter=200, line_search_fn="strong_wolfe")

    def closure():
        lbfgs.zero_grad()
        lo = ((torch.log(model_sigma(params, lnA, s, surf, variant)) - y) ** 2).mean()
        lo.backward()
        return lo
    lbfgs.step(closure)
    with torch.no_grad():
        res = torch.log(model_sigma(params, lnA, s, surf, variant)) - y
    return {"params": {n: float(v) for n, v in params.items()},
            "physical": {n.replace("ln_", ""): float(torch.exp(v)) for n, v in params.items()},
            "rmse_log": float(res.pow(2).mean().sqrt()), "n_pixels": int(len(y))}


def evaluate(fits, V):
    """Error del σ mediano por caso (pared por exposición y mesa)."""
    out = {}
    for X, mid in V:
        lnA, y, s, surf = (X[:, i].to(DEVICE).double() for i in range(4))
        for key, m in (("wall_long", (surf == 0) & (s == 0)), ("wall_short", (surf == 0) & (s == 1)),
                       ("table", surf == 1)):
            if m.sum() < 200:
                continue
            d = out.setdefault(f"{mid}_{key}", {"obs": [], **{v: [] for v in fits}})
            d["obs"].append(float(torch.exp(y[m]).median()))
            for v, f in fits.items():
                p = {n: torch.tensor(val, dtype=torch.float64, device=DEVICE) for n, val in f["params"].items()}
                d[v].append(float(model_sigma(p, lnA[m], s[m], surf[m], v).median()))
    return {k: {"sigma_obs_mm": float(np.mean(d["obs"])),
                **{v: 100 * (np.mean(d["obs"]) / np.mean(d[v]) - 1) for v in fits}} for k, d in out.items()}


def main() -> None:
    print("cómputo en", describe(), flush=True)
    t0 = time.time()
    C = pixel_table(sessions(("C01", "C02", "C03", "C04", "C05")), 10, "C")
    XC = torch.cat([x for x, _ in C])
    fits = {v: fit(XC, v) for v in ("P0", "P1", "P2")}
    for v, f in fits.items():
        print(v, json.dumps(f["physical"]), f"rmse_log {f['rmse_log']:.3f}", flush=True)
    V = pixel_table(sessions(("V01", "V02", "V03", "V04"), V_REPS), 1, "V")
    cases = evaluate(fits, V)
    summary = {v: {"max_abs_err_wall_pct": max(abs(c[v]) for k, c in cases.items() if "wall" in k),
                   "max_abs_err_table_pct": max(abs(c[v]) for k, c in cases.items() if "table" in k)}
               for v in fits}
    OUT.write_text(json.dumps({"device": describe(), "fits": fits, "per_case": cases, "summary": summary},
                              indent=2), encoding="utf-8")
    for k, c in cases.items():
        print(f"  {k:16s} obs {c['sigma_obs_mm']:6.2f}  " + "  ".join(f"{v} {c[v]:+6.1f} %" for v in fits))
    print(json.dumps(summary, indent=1), f"\nlisto en {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
