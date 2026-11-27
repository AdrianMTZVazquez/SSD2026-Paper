"""Modelos de ruido por amplitud (tipo Belhedi 2012/2015) contra el modelo por régimen (GPU).

Uso (desde SSD/):  python -m analysis.nll_amplitude

Responde a la objeción "el ruido ToF ya se explica con la amplitud". Todos los
modelos se ajustan SOLO con caracterización (C01–C05), por mínimos cuadrados de
ln σ_píxel, y después se reescala la ordenada para que el error normalizado en C
tenga SD = 1 (misma oportunidad de calibración para todos). Se evalúan en V01–V04
con la amplitud y el régimen de CADA frame (lo disponible en tiempo real):

    amp            ln σ = a + b·ln A                        (sin régimen)
    amp_pos        ln σ = a + b·ln A + c·ρ²                 (Belhedi 2015: amplitud + posición)
    amp_regime     ln σ = a_r + b_r·ln A                    (amplitud, un ajuste por régimen)
    namp           ln σ = a + b·ln A_norm                   (amplitud normalizada por exposición)
    ours           ln σ = a_r + b_r·d                       (modelo del paper)
    oracle         σ empírico del píxel en la sesión

ρ es la distancia radial al centro de la imagen normalizada por la semidiagonal.
Escribe data/derived/nll_amplitude.json.
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path

import torch

from itof_acquisition.config import PROTOCOL
from itof_acquisition.planner import measurement_path

from .gpu import NLL, NormalEq, classify, describe, prefetch, sigma_ours

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "derived" / "nll_amplitude.json"
KINDS = ("amp", "amp_pos", "amp_regime", "namp")
NPAR = {"amp": 2, "amp_pos": 3, "amp_regime": 4, "namp": 2}


def sessions(mids, data=ROOT / "data"):
    return [measurement_path(data, PROTOCOL[m]) / f"rep_{r:02d}"
            for m in mids for r in range(1, PROTOCOL[m].repetitions + 1)]


def design(kind: str, la: torch.Tensor, rho2: torch.Tensor, short: torch.Tensor) -> torch.Tensor:
    one = torch.ones_like(la)
    if kind in ("amp", "namp"):
        return torch.stack([one, la], -1)
    if kind == "amp_pos":
        return torch.stack([one, la, rho2.expand_as(la)], -1)
    s = short.to(la.dtype)
    return torch.stack([one - s, la * (1 - s), s, la * s], -1)


def sigma_amp(kind, coef, log_scale, a, an, rho2):
    la = torch.log(torch.clamp(an if kind == "namp" else a, min=1.0))
    return torch.exp(design(kind, la, rho2, classify(a, an)) @ coef + log_scale)


def nanstd0(e: torch.Tensor) -> torch.Tensor:
    m = torch.isfinite(e)
    n = m.sum(0)
    return torch.sqrt(torch.where(m, e, 0.0).pow(2).sum(0) / n)


def fit_on_characterization(paths) -> dict:
    eqs = {k: NormalEq(NPAR[k]) for k in KINDS}
    cache = []
    for _, g in prefetch(paths, step=5):
        sd = nanstd0(g["e"])
        amp = torch.nanmedian(g["a"], 0).values
        short = classify(amp, torch.nanmedian(g["an"], 0).values)
        namp = torch.nanmedian(g["an"], 0).values
        ok = torch.isfinite(sd) & (sd > 0) & (amp > 0) & (namp > 0)
        la, lna = torch.log(amp[ok]), torch.log(namp[ok])
        y = torch.log(sd[ok])
        for k in KINDS:
            eqs[k].add(design(k, lna if k == "namp" else la, g["rho2"][ok], short[ok]), y)
        cache.append({k: g[k].cpu() for k in ("a", "an", "e", "rho2")})
    coef = {k: eqs[k].solve().float() for k in KINDS}
    # recalibración de escala en C con amplitud y régimen POR FRAME (como en la evaluación)
    num = {k: 0.0 for k in KINDS}
    den = {k: 0 for k in KINDS}
    for c in cache:
        a, an, e, rho2 = (c[k].to("cuda" if torch.cuda.is_available() else "cpu") for k in ("a", "an", "e", "rho2"))
        for k in KINDS:
            s = sigma_amp(k, coef[k], 0.0, a, an, rho2)
            ok = torch.isfinite(e) & torch.isfinite(s)
            num[k] += float((e[ok].double() ** 2 / s[ok].double() ** 2).sum())
            den[k] += int(ok.sum())
    return {k: {"coef": coef[k].tolist(), "log_scale": 0.5 * math.log(num[k] / den[k])} for k in KINDS}


def main() -> None:
    print("cómputo en", describe(), flush=True)
    t0 = time.time()
    fit = fit_on_characterization(sessions(("C01", "C02", "C03", "C04", "C05")))
    print(f"ajustes en C ({time.time() - t0:.0f} s):", json.dumps(fit), flush=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    coefs = {k: torch.tensor(fit[k]["coef"], device=dev) for k in KINDS}
    models = KINDS + ("ours", "oracle")
    acc = {m: NLL() for m in models}
    by_case = {}
    for mid in ("V01", "V02", "V03", "V04"):
        case = {m: NLL() for m in models}
        for _, g in prefetch(sessions((mid,))):
            a, an, z, e, rho2 = g["a"], g["an"], g["z"], g["e"], g["rho2"]
            sig = {k: sigma_amp(k, coefs[k], fit[k]["log_scale"], a, an, rho2) for k in KINDS}
            sig["ours"] = sigma_ours(a, an, z)
            sig["oracle"] = nanstd0(e)[None]
            for m in models:
                acc[m].add(e, sig[m])
                case[m].add(e, sig[m])
        by_case[mid] = {m: case[m].result() for m in models}
        print(f"  {mid} ({time.time() - t0:.0f} s): " + ", ".join(
            f"{m} {by_case[mid][m]['nll_bits']:.3f}/{by_case[mid][m]['normalized_sd']:.2f}" for m in models), flush=True)
    res = {m: acc[m].result() for m in models}
    for m in models:
        res[m]["gain_of_ours_bits"] = res[m]["nll_bits"] - res["ours"]["nll_bits"]
    OUT.write_text(json.dumps({"device": describe(), "fit_on_characterization": fit, "validation": res,
                               "by_case": by_case}, indent=2), encoding="utf-8")
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
