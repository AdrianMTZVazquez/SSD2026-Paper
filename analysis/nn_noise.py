"""Modelo de ruido con red neuronal (MLP heterocedástico) contra modelos lineales (GPU).

Uso (desde SSD/):  python -m analysis.nn_noise

La red predice ln σ por píxel y frame a partir de variables disponibles en
tiempo real y se entrena minimizando directamente la NLL gaussiana del error
temporal. Variables:

    ln A (amplitud cruda), ln Ã (amplitud normalizada), d (profundidad, m),
    s (exposición corta), ρ² (radio en la imagen), cos θ (ángulo de incidencia,
    de la normal local de la superficie media de la sesión).

Variantes (todas entrenadas SÓLO con C01–C05; evaluación en V01–V04):

    lin_wall        lineal en las 6 variables, entrenada con pared
    nn_wall         MLP, entrenada con pared
    lin_wall_table  lineal, entrenada con pared + mesa de C
    nn_wall_table   MLP, entrenada con pared + mesa de C

La mesa de V es una superficie vista en entrenamiento sólo para *_wall_table, y
a distancias distintas. Ninguna variante ve una superficie nueva; eso requiere un
tercer objetivo (prueba de reflectancia).

Escribe data/derived/nn_noise.json.
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path

import h5py
import numpy as np
import torch
import torch.nn as nn

from itof_acquisition.config import PROTOCOL
from itof_acquisition.planner import measurement_path

from .amplitude_model import table_mask
from .gpu import DEVICE, NLL, classify, describe, sigma_distance_regime
from .quicklook import Window

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "derived" / "nn_noise.json"
TRAIN_STEP = 10            # frames de C usados (cada 10.º)
PX_PER_REGION = 3000       # píxeles por región y sesión de C para entrenar
STEPS, BATCH = 4000, 65536
torch.manual_seed(0)


def sessions(mids):
    return [measurement_path(ROOT / "data", PROTOCOL[m]) / f"rep_{r:02d}"
            for m in mids for r in range(1, PROTOCOL[m].repetitions + 1)]


def load(path: Path, step: int = 1):
    with h5py.File(path / "frames.h5", "r") as f:
        n = int(f["session/committed_frames"][()])
        g = {k: torch.from_numpy(f[f"frames/{k}"][0:n:step]).to(DEVICE)
             for k in ("z", "amplitude", "norm_amplitude", "confidence")}
        xm = torch.from_numpy(f["frames/x"][0:min(n, 60)].astype(np.float32)).to(DEVICE)
        ym = torch.from_numpy(f["frames/y"][0:min(n, 60)].astype(np.float32)).to(DEVICE)
    z = g["z"].float()
    z[((g["confidence"] & 1) == 1) | (z <= 0)] = float("nan")
    k = z.shape[0]
    e = (z - torch.nanmean(z, 0)) * math.sqrt(k / (k - 1))
    H, W = z.shape[1:]
    # normal local de la superficie media -> cos del ángulo de incidencia
    P = torch.stack([torch.nanmedian(xm, 0).values, torch.nanmedian(ym, 0).values,
                     torch.nanmedian(z[:60], 0).values], -1)                 # H×W×3
    du = torch.zeros_like(P)
    dv = torch.zeros_like(P)
    du[:, 2:-2] = P[:, 4:] - P[:, :-4]
    dv[2:-2] = P[4:] - P[:-4]
    nrm = torch.linalg.cross(du, dv, dim=-1)
    cos = (torch.abs((nrm * P).sum(-1)) / (nrm.norm(dim=-1) * P.norm(dim=-1) + 1e-9))
    cos = torch.nan_to_num(cos, nan=1.0).clamp(0.05, 1.0)
    yy, xx = torch.meshgrid(torch.arange(H, device=DEVICE), torch.arange(W, device=DEVICE), indexing="ij")
    rho2 = (((yy - H / 2) ** 2 + (xx - W / 2) ** 2) / ((H / 2) ** 2 + (W / 2) ** 2)).float()
    r, c = Window().slices(H, W)
    wall = torch.zeros(H, W, dtype=torch.bool, device=DEVICE)
    wall[r, c] = True
    return {"z": z, "a": g["amplitude"].float(), "an": g["norm_amplitude"].float(), "e": e,
            "rho2": rho2, "cos": cos, "wall": wall, "table": table_mask(z, H, W)}


def feats(g, idx=None):
    """Matriz de variables (frames × píxeles × 6) normalizada."""
    a, an, z = g["a"], g["an"], g["z"]
    rho2, cos = g["rho2"], g["cos"]
    if idx is not None:
        a, an, z, rho2, cos = a[:, idx], an[:, idx], z[:, idx], rho2[idx], cos[idx]
    F = torch.stack([(torch.log(a.clamp(min=1)) - 5) / 2, (torch.log(an.clamp(min=1)) - 5) / 2,
                     (z.clamp(300, 2500) / 1000 - 1.2), classify(a, an).float(),
                     rho2.expand_as(a), cos.expand_as(a) - 0.8], -1)
    return F


class Lin(nn.Module):
    def __init__(self, k=6):
        super().__init__()
        self.l = nn.Linear(k, 1)

    def forward(self, x):
        return self.l(x).squeeze(-1) + 2.5


class MLP(nn.Module):
    def __init__(self, k=6, h=64):
        super().__init__()
        self.f = nn.Sequential(nn.Linear(k, h), nn.SiLU(), nn.Linear(h, h), nn.SiLU(), nn.Linear(h, 1))

    def forward(self, x):
        return self.f(x).squeeze(-1) + 2.5


def build_training(with_table: bool):
    Xs, Es = [], []
    gen = torch.Generator(device="cpu").manual_seed(1)
    for p in sessions(("C01", "C02", "C03", "C04", "C05")):
        g = load(p, TRAIN_STEP)
        for reg in ("wall", "table") if with_table else ("wall",):
            idx = torch.nonzero(g[reg].flatten()).squeeze(1).cpu()
            if len(idx) < 200:
                continue
            idx = idx[torch.randperm(len(idx), generator=gen)[:PX_PER_REGION]].to(DEVICE)
            F = feats({**g, **{k: g[k].flatten(1) for k in ("a", "an", "z")},
                       "rho2": g["rho2"].flatten(), "cos": g["cos"].flatten()}, idx)
            E = g["e"].flatten(1)[:, idx]
            ok = torch.isfinite(E) & torch.isfinite(F).all(-1)
            Xs.append(F[ok].cpu())
            Es.append(E[ok].cpu())
    return torch.cat(Xs), torch.cat(Es)


def train(model: nn.Module, X: torch.Tensor, E: torch.Tensor) -> nn.Module:
    model = model.to(DEVICE)
    X, E = X.to(DEVICE), E.to(DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=3e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, STEPS)
    for it in range(STEPS):
        b = torch.randint(0, len(X), (BATCH,), device=DEVICE)
        ls = model(X[b])
        loss = (ls + 0.5 * E[b] ** 2 * torch.exp(-2 * ls)).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
    return model.eval()


@torch.no_grad()
def evaluate(models: dict[str, nn.Module]):
    names = list(models) + ["dist_regime", "oracle"]
    acc = {reg: {m: NLL() for m in names} for reg in ("wall", "table")}
    per_case = {}
    for mid in ("V01", "V02", "V03", "V04"):
        case = {}
        for p in sessions((mid,)):
            g = load(p)
            e = g["e"]
            fin = torch.isfinite(e)
            sd = torch.sqrt(torch.where(fin, e, 0.0).pow(2).sum(0) / fin.sum(0))
            short_px = classify(torch.nanmedian(g["a"], 0).values, torch.nanmedian(g["an"], 0).values)
            F = feats(g)
            sig = {m: torch.exp(mod(F)) for m, mod in models.items()}
            sig["dist_regime"] = sigma_distance_regime(g["a"], g["an"], g["z"])
            sig["oracle"] = sd[None].expand_as(e)
            regions = {"wall_long": g["wall"] & ~short_px, "wall_short": g["wall"] & short_px, "table": g["table"]}
            for m in names:
                for reg in ("wall", "table"):
                    acc[reg][m].add(e[:, g[reg]], sig[m][:, g[reg]])
                rms = torch.sqrt(torch.nanmean(torch.where(fin, sig[m], float("nan")) ** 2, 0))
                for reg, mask in regions.items():
                    if mask.sum() >= 200:
                        case.setdefault(reg, {}).setdefault(m, []).append(float(rms[mask].median()))
            for reg, mask in regions.items():
                if mask.sum() >= 200:
                    case.setdefault(reg, {}).setdefault("obs", []).append(float(sd[mask].median()))
        for reg, d in case.items():
            obs = float(np.mean(d["obs"]))
            per_case[f"{mid}_{reg}"] = {"sigma_obs_mm": obs, **{
                m: 100 * (obs / float(np.mean(d[m])) - 1) for m in names if m != "oracle"}}
        print(f"  {mid}", flush=True)
    summary = {}
    for m in names:
        row = {f"nll_{reg}_bits": acc[reg][m].result()["nll_bits"] for reg in acc}
        row |= {f"sd_{reg}": acc[reg][m].result()["normalized_sd"] for reg in acc}
        if m != "oracle":
            row["max_abs_err_wall_pct"] = max(abs(v[m]) for k, v in per_case.items() if "wall" in k)
            row["max_abs_err_table_pct"] = max(abs(v[m]) for k, v in per_case.items() if "table" in k)
            row["errors_pct"] = {k: round(v[m], 1) for k, v in per_case.items()}
        summary[m] = row
    return summary, per_case


def main() -> None:
    print("cómputo en", describe(), flush=True)
    t0 = time.time()
    models = {}
    for with_table in (False, True):
        X, E = build_training(with_table)
        tag = "wall_table" if with_table else "wall"
        print(f"entrenamiento {tag}: {len(X) / 1e6:.1f} M muestras ({time.time() - t0:.0f} s)", flush=True)
        models[f"lin_{tag}"] = train(Lin(), X, E)
        models[f"nn_{tag}"] = train(MLP(), X, E)
        print(f"  entrenado ({time.time() - t0:.0f} s)", flush=True)
    summary, per_case = evaluate(models)
    OUT.write_text(json.dumps({"device": describe(), "summary": summary, "per_case": per_case,
                               "lin_weights": {k: m.l.weight.detach().cpu().tolist()[0]
                                               for k, m in models.items() if k.startswith("lin")},
                               "features": ["lnA", "lnA_norm", "d", "short", "rho2", "cos_incidence"]},
                              indent=2), encoding="utf-8")
    for m, row in summary.items():
        print(f"{m:16s} NLL pared {row['nll_wall_bits']:.3f} mesa {row['nll_table_bits']:.3f} | "
              f"SD {row['sd_wall']:.2f}/{row['sd_table']:.2f} | max|err| pared "
              f"{row.get('max_abs_err_wall_pct', 0):5.1f} mesa {row.get('max_abs_err_table_pct', 0):5.1f}")
        if "errors_pct" in row:
            print("     ", row["errors_pct"])
    print(f"listo en {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
