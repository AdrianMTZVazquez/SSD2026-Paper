"""Selección del modelo de ruido: variantes en amplitud, régimen y distancia (GPU).

Uso (desde SSD/):  python -m analysis.model_selection

Todas las variantes son lineales en ln σ, se ajustan con los píxeles de pared de
C01–C05 (ROI, cada 5.º frame; ln σ_píxel contra las variables medianas del
píxel) y se recalibra la ordenada para que el error normalizado en C tenga SD 1
usando las variables de CADA frame. Se evalúan sin reajustar en V01–V04, en la
pared (ROI) y en la mesa negra (fuera de muestra), con:

* NLL (bits/muestra) y SD normalizada;
* error del σ mediano por caso: mediana sobre píxeles de la SD temporal medida
  contra la mediana de sqrt(media temporal de σ_pred²).

Variables: L = ln A (amplitud cruda), d = profundidad del frame en m (acotada a
0.5–1.8), s = 1 si exposición corta.

Escribe data/derived/model_selection.json.
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np
import torch

from itof_acquisition.config import PROTOCOL
from itof_acquisition.planner import measurement_path

from .amplitude_model import table_mask
from .gpu import DEVICE, NLL, NormalEq, classify, describe, prefetch, sigma_distance_regime
from .quicklook import Window

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "derived" / "model_selection.json"

VARIANTS = {
    # nombre: (descripción, función de diseño(L, d, s) -> columnas)
    "amp": ("ln A", lambda L, d, s: [torch.ones_like(L), L]),
    "amp_offset_regime": ("ln A + regime offset", lambda L, d, s: [1 - s, s, L]),
    "amp_regime": ("ln A per regime", lambda L, d, s: [1 - s, s, L * (1 - s), L * s]),
    "amp_dist": ("ln A + d", lambda L, d, s: [torch.ones_like(L), L, d]),
    "amp_dist_offset_regime": ("ln A + d + regime offset", lambda L, d, s: [1 - s, s, L, d]),
    "dist_regime_refit": ("d per regime (refit per pixel)", lambda L, d, s: [1 - s, s, d * (1 - s), d * s]),
}


def sessions(mids):
    return [measurement_path(ROOT / "data", PROTOCOL[m]) / f"rep_{r:02d}"
            for m in mids for r in range(1, PROTOCOL[m].repetitions + 1)]


def features(a, an, z):
    L = torch.log(torch.clamp(a, min=1.0)).double()
    d = (torch.clamp(z, 500, 1800) / 1000).double()
    s = classify(a, an).double()
    return L, d, s


def design(kind, L, d, s):
    return torch.stack(VARIANTS[kind][1](L, d, s), -1)


def fit_all():
    eqs = {k: None for k in VARIANTS}
    cache = []
    for _, g in prefetch(sessions(("C01", "C02", "C03", "C04", "C05")), step=5):
        e = g["e"]
        m = torch.isfinite(e)
        sd = torch.sqrt(torch.where(m, e, 0.0).pow(2).sum(0) / m.sum(0))
        amp = torch.nanmedian(g["a"], 0).values
        L, d, s = features(amp, torch.nanmedian(g["an"], 0).values, torch.nanmedian(g["z"], 0).values)
        ok = torch.isfinite(sd) & (sd > 0) & (amp > 0) & torch.isfinite(d)
        y = torch.log(sd[ok]).double()
        for k in VARIANTS:
            X = design(k, L[ok], d[ok], s[ok])
            if eqs[k] is None:
                eqs[k] = NormalEq(X.shape[1])
            eqs[k].add(X, y)
        cache.append({k: g[k].cpu() for k in ("a", "an", "z", "e")})
    coef = {k: eqs[k].solve() for k in VARIANTS}
    num = {k: 0.0 for k in VARIANTS}
    den = 0
    for c in cache:
        a, an, z, e = (c[k].to(DEVICE) for k in ("a", "an", "z", "e"))
        ok = torch.isfinite(e) & torch.isfinite(z)
        den += int(ok.sum())
        for k in VARIANTS:
            sp = predict(k, coef[k], 0.0, a, an, z)
            num[k] += float((e[ok].double() ** 2 / sp[ok] ** 2).sum())
    return {k: {"coef": coef[k].tolist(), "log_scale": 0.5 * math.log(num[k] / den)} for k in VARIANTS}


def predict(kind, coef, log_scale, a, an, z):
    L, d, s = features(a, an, z)
    return torch.exp(design(kind, L, d, s) @ torch.as_tensor(coef, dtype=torch.float64, device=DEVICE) + log_scale)


def main() -> None:
    print("cómputo en", describe(), flush=True)
    t0 = time.time()
    fit = fit_all()
    print(f"ajustes ({time.time() - t0:.0f} s)", flush=True)
    models = list(VARIANTS) + ["dist_regime_legacy", "oracle"]
    acc = {reg: {m: NLL() for m in models} for reg in ("wall", "table")}
    per_case = {}
    for mid in ("V01", "V02", "V03", "V04"):
        case = {}
        for _, g in prefetch(sessions((mid,)), window=None):
            z, a, an, e = g["z"], g["a"], g["an"], g["e"]
            H, W = z.shape[1:]
            r, c = Window().slices(H, W)
            wall = torch.zeros(H, W, dtype=torch.bool, device=DEVICE)
            wall[r, c] = True
            tmask = table_mask(z, H, W)
            fin = torch.isfinite(e)
            sd = torch.sqrt(torch.where(fin, e, 0.0).pow(2).sum(0) / fin.sum(0))
            short_px = classify(torch.nanmedian(a, 0).values, torch.nanmedian(an, 0).values)
            sig = {k: predict(k, fit[k]["coef"], fit[k]["log_scale"], a, an, z) for k in VARIANTS}
            sig["dist_regime_legacy"] = sigma_distance_regime(a, an, z).double()
            sig["oracle"] = sd[None].double()
            regions = {"wall_long": wall & ~short_px, "wall_short": wall & short_px, "table": tmask}
            for m in models:
                sp = sig[m].expand_as(e)
                for reg, mask in (("wall", wall), ("table", tmask)):
                    acc[reg][m].add(e[:, mask], sp[:, mask])
                rms = torch.sqrt(torch.nanmean(torch.where(fin, sp, float("nan")) ** 2, 0))
                for reg, mask in regions.items():
                    if mask.sum() >= 200:
                        case.setdefault(reg, {}).setdefault(m, []).append(float(rms[mask].median()))
            for reg, mask in regions.items():
                if mask.sum() >= 200:
                    case.setdefault(reg, {}).setdefault("obs", []).append(float(sd[mask].median()))
        for reg, d in case.items():
            obs = float(np.mean(d["obs"]))
            per_case[f"{mid}_{reg}"] = {"sigma_obs_mm": obs, **{
                m: {"sigma_pred_mm": float(np.mean(d[m])), "error_pct": 100 * (obs / float(np.mean(d[m])) - 1)}
                for m in models if m != "oracle"}}
        print(f"  {mid} ({time.time() - t0:.0f} s)", flush=True)
    summary = {}
    for m in models:
        row = {f"nll_{reg}_bits": acc[reg][m].result()["nll_bits"] for reg in acc}
        row |= {f"sd_{reg}": acc[reg][m].result()["normalized_sd"] for reg in acc}
        if m != "oracle":
            errs = {k: v[m]["error_pct"] for k, v in per_case.items()}
            row["max_abs_err_wall_pct"] = max(abs(v) for k, v in errs.items() if "wall" in k)
            row["max_abs_err_table_pct"] = max(abs(v) for k, v in errs.items() if "table" in k)
            row["errors_pct"] = {k: round(v, 1) for k, v in errs.items()}
        summary[m] = row
    OUT.write_text(json.dumps({"device": describe(), "variants": {k: v[0] for k, v in VARIANTS.items()},
                               "fit": fit, "summary": summary, "per_case": per_case}, indent=2), encoding="utf-8")
    for m, row in summary.items():
        print(f"{m:24s} NLL pared {row['nll_wall_bits']:.3f} mesa {row['nll_table_bits']:.3f} | "
              f"SD {row['sd_wall']:.2f}/{row['sd_table']:.2f} | max|err| pared {row.get('max_abs_err_wall_pct', 0):5.1f} "
              f"mesa {row.get('max_abs_err_table_pct', 0):5.1f}")
        if "errors_pct" in row:
            print("      ", row["errors_pct"])
    print(f"listo en {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
