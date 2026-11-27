"""T01: ¿la pendiente térmica depende de la exposición o de la posición? + origen del modo común (GPU).

Uso (desde SSD/):  python -m analysis.t01_spatial

Una sola pasada por la sesión T01 (imagen completa, bloques de 60 s):

A1  Por píxel: profundidad media de cada bloque -> pendiente mm/°C contra la
    temperatura media del bloque. Se usan sólo píxeles con régimen estable en
    todos los bloques. Luego:
      * pendiente mediana por anillo radial (ρ) y régimen;
      * regresión pendiente ~ régimen + ρ² (efecto de la exposición a posición fija);
      * comparación en la franja de ρ donde coexisten ambos regímenes.
A2  Por frame (ROI central, por régimen): profundidad media y amplitud media,
    sin tendencia lenta (media móvil de 15 s). Correlación entre ambas series y
    entre los modos comunes de los dos regímenes.

Escribe data/derived/t01_spatial.json y data/derived/t01_slope_map.npz.
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path

import h5py
import numpy as np
import torch

from itof_acquisition.config import PROTOCOL
from itof_acquisition.planner import measurement_path

from .gpu import DEVICE, classify, describe
from .quicklook import Window

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "derived"
SESSION = measurement_path(ROOT / "data", PROTOCOL["T01"]) / "rep_01"
BLOCK_S = 60.0
CHUNK = 211            # frames por lectura (~30 s)


def main() -> None:
    print("cómputo en", describe(), flush=True)
    t0 = time.time()
    with h5py.File(SESSION / "frames.h5", "r") as f:
        n = int(f["session/committed_frames"][()])
        H, W = f["frames/z"].shape[1:]
        tns = f["frames/host_monotonic_ns"][:n].astype(np.float64)
        temp = f["frames/illumination_temp_c"][:n].astype(np.float64)
        t = (tns - tns[0]) * 1e-9
        fps = (n - 1) / t[-1]
        bs = int(round(BLOCK_S * fps))
        nb = n // bs
        r, c = Window().slices(H, W)
        roi = torch.zeros(H, W, dtype=torch.bool, device=DEVICE)
        roi[r, c] = True
        zsum = torch.zeros(nb, H, W, dtype=torch.float64, device=DEVICE)
        zcnt = torch.zeros(nb, H, W, dtype=torch.float64, device=DEVICE)
        nshort = torch.zeros(nb, H, W, dtype=torch.float32, device=DEVICE)
        cm = {k: [] for k in ("z_long", "z_short", "a_long", "a_short")}
        for s0 in range(0, nb * bs, CHUNK):
            s1 = min(s0 + CHUNK, nb * bs)
            z = torch.from_numpy(f["frames/z"][s0:s1]).to(DEVICE).float()
            a = torch.from_numpy(f["frames/amplitude"][s0:s1]).to(DEVICE).float()
            an = torch.from_numpy(f["frames/norm_amplitude"][s0:s1]).to(DEVICE).float()
            conf = torch.from_numpy(f["frames/confidence"][s0:s1]).to(DEVICE)
            ok = ((conf & 1) == 0) & (z > 0)
            short = classify(a, an)
            blk = torch.arange(s0, s1, device=DEVICE) // bs
            zz = torch.where(ok, z, 0.0).double()
            zsum.index_add_(0, blk, zz)
            zcnt.index_add_(0, blk, ok.double())
            nshort.index_add_(0, blk, short.float())
            for reg, m in (("long", ~short), ("short", short)):
                mm = (m & ok & roi).float()
                cnt = mm.sum((1, 2)).clamp(min=1)
                cm[f"z_{reg}"].append(((z * mm).sum((1, 2)) / cnt).cpu())
                cm[f"a_{reg}"].append(((a * mm).sum((1, 2)) / cnt).cpu())
            if (s0 // CHUNK) % 20 == 0:
                print(f"  {s1 / n * 100:5.1f} %  ({time.time() - t0:.0f} s)", flush=True)
    tb = torch.tensor([temp[i * bs:(i + 1) * bs].mean() for i in range(nb)], dtype=torch.float64, device=DEVICE)
    zmean = zsum / zcnt                                            # nb × H × W
    frac_short = nshort / bs
    stable_short = (frac_short > 0.9).all(0)
    stable_long = (frac_short < 0.1).all(0)
    full = (zcnt > 0.9 * bs).all(0)
    # pendiente por píxel (mínimos cuadrados contra la temperatura del bloque)
    tc = tb - tb.mean()
    slope = ((zmean - zmean.mean(0)) * tc[:, None, None]).sum(0) / (tc ** 2).sum()
    yy, xx = torch.meshgrid(torch.arange(H, device=DEVICE), torch.arange(W, device=DEVICE), indexing="ij")
    rho = torch.sqrt(((yy - H / 2) ** 2 + (xx - W / 2) ** 2).double() / ((H / 2) ** 2 + (W / 2) ** 2))
    zfinal = zmean[-5:].mean(0)

    res = {"device": describe(), "frames": n, "blocks": nb, "temp_range_c": [float(tb.min()), float(tb.max())],
           "pixels": {"stable_short": int((stable_short & full).sum()), "stable_long": int((stable_long & full).sum()),
                      "switching": int((full & ~stable_short & ~stable_long).sum())}}
    edges = np.round(np.arange(0, 1.0001, 0.1), 2)
    rings = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        ring = (rho >= lo) & (rho < hi) & full
        row = {"rho_lo": float(lo), "rho_hi": float(hi)}
        for reg, m in (("short", stable_short), ("long", stable_long)):
            sel = ring & m
            row[f"n_{reg}"] = int(sel.sum())
            if sel.sum() >= 50:
                v = slope[sel]
                row[f"slope_{reg}"] = float(v.median())
                row[f"slope_{reg}_iqr"] = [float(v.quantile(0.25)), float(v.quantile(0.75))]
                row[f"depth_{reg}_mm"] = float(zfinal[sel].median())
        rings.append(row)
    res["rings"] = rings
    # regresión pendiente ~ 1 + corto + ρ² + profundidad (todas las variables por píxel)
    sel = full & (stable_short | stable_long) & torch.isfinite(slope)
    X = torch.stack([torch.ones_like(rho[sel]), stable_short[sel].double(), rho[sel] ** 2,
                     (zfinal[sel] - 1200) / 1000], -1)
    y = slope[sel]
    beta = torch.linalg.lstsq(X, y[:, None]).solution.squeeze()
    resid = y - X @ beta
    cov = torch.linalg.inv(X.T @ X) * (resid ** 2).mean()
    res["regression"] = {"terms": ["intercept", "short", "rho2", "depth_per_m"],
                         "beta_mm_per_c": [float(v) for v in beta],
                         "se": [float(v) for v in torch.sqrt(torch.diag(cov))],
                         "r2": float(1 - resid.var() / y.var()), "n": int(sel.sum())}
    # franja de coexistencia: anillos con ≥200 píxeles de cada régimen
    both = [g for g in rings if g["n_short"] >= 200 and g["n_long"] >= 200]
    res["overlap_rings"] = both
    np.savez_compressed(OUT / "t01_slope_map.npz", slope=slope.cpu().numpy(), rho=rho.cpu().numpy(),
                        stable_short=stable_short.cpu().numpy(), stable_long=stable_long.cpu().numpy(),
                        full=full.cpu().numpy(), zfinal=zfinal.cpu().numpy(), temp_blocks=tb.cpu().numpy())

    # A2: modo común
    def detrend(x: np.ndarray, w: int) -> np.ndarray:
        k = np.ones(w) / w
        return x - np.convolve(np.pad(x, (w // 2, w - 1 - w // 2), mode="edge"), k, mode="valid")
    w = int(round(15 * fps))
    s = {k: detrend(torch.cat(v).numpy().astype(np.float64), w) for k, v in cm.items()}
    corr = lambda u, v: float(np.corrcoef(u, v)[0, 1])  # noqa: E731
    res["common_mode"] = {
        "sd_mm": {"long": float(s["z_long"].std()), "short": float(s["z_short"].std())},
        "corr_depth_vs_amplitude": {"long": corr(s["z_long"], s["a_long"]), "short": corr(s["z_short"], s["a_short"])},
        "corr_long_vs_short_depth": corr(s["z_long"], s["z_short"]),
        "corr_long_vs_short_amplitude": corr(s["a_long"], s["a_short"]),
        "lag1_autocorr": {"long": corr(s["z_long"][1:], s["z_long"][:-1]),
                          "short": corr(s["z_short"][1:], s["z_short"][:-1])},
    }
    (OUT / "t01_spatial.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"listo en {time.time() - t0:.0f} s")
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
