"""Datos compactos para la página explicativa del ruido por píxel (GPU).

Uso (desde SSD/):  python -m analysis.explainer_data

Escribe data/derived/explainer/ruido_pixel.json y ruido_mapas.json:
serie temporal de un píxel por régimen, autocorrelación, desviación de Allan
(píxel contra promedio de la ROI), nube σ(A) binned por régimen y superficie con
el modelo físico P1, histograma del error normalizado, curvas de promediado,
deriva térmica de T01 y mapas de amplitud, σ y régimen de V03.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import torch

from itof_acquisition.config import PROTOCOL
from itof_acquisition.planner import measurement_path

from .amplitude_model import table_mask
from .gpu import DEVICE, classify, describe, prefetch
from .physical_model import model_sigma
from .quicklook import Window

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "derived" / "explainer"
FPS = 7.04


def sess(mid, rep):
    return measurement_path(ROOT / "data", PROTOCOL[mid]) / f"rep_{rep:02d}"


def load_roi(path, step=1):
    with h5py.File(path / "frames.h5", "r") as f:
        n = int(f["session/committed_frames"][()])
        H, W = f["frames/z"].shape[1:]
        r, c = Window().slices(H, W)
        z = torch.from_numpy(f["frames/z"][0:n:step, r, c].astype(np.float32)).to(DEVICE)
        conf = torch.from_numpy(f["frames/confidence"][0:n:step, r, c]).to(DEVICE)
    z[((conf & 1) == 1) | (z <= 0)] = float("nan")
    return z


def pixel_part(mid, label):
    z = load_roi(sess(mid, 1))
    good = torch.isfinite(z).all(0)
    zc = torch.where(good, z, 0.0)
    e = zc - zc.mean(0)
    sd = e.std(0)
    # píxel representativo: el de σ mediano dentro de la ROI
    flat_sd = torch.where(good, sd, float("nan")).flatten()
    med = torch.nanmedian(flat_sd)
    idx = int(torch.nan_to_num((flat_sd - med).abs(), nan=float("inf")).argmin())
    i, j = divmod(idx, z.shape[2])
    series = e[:420, i, j].cpu().numpy()
    # autocorrelación media por píxel y del promedio de la ROI (modo común)
    E = e[:, good]
    E = E / E.std(0)
    lags = list(range(0, 31))
    acf_px = [1.0] + [float((E[k:] * E[:-k]).mean()) for k in lags[1:]]
    cm = E.mean(1)
    cm = (cm - cm.mean()) / cm.std()
    acf_cm = [1.0] + [float((cm[k:] * cm[:-k]).mean()) for k in lags[1:]]
    # Allan (no traslapada) de píxel individual (media de 400 píxeles) y del promedio de la ROI
    Epx = e[:, good][:, torch.randperm(int(good.sum()), generator=torch.Generator().manual_seed(0))[:400].to(DEVICE)]
    roi_mean = e[:, good].mean(1)
    taus, ad_px, ad_roi = [], [], []
    m = 1
    while m <= len(e) // 4:
        k = len(e) // m
        bp = Epx[:k * m].reshape(k, m, -1).mean(1)
        br = roi_mean[:k * m].reshape(k, m).mean(1)
        ad_px.append(float(torch.sqrt(0.5 * ((bp[1:] - bp[:-1]) ** 2).mean(0)).mean()))
        ad_roi.append(float(torch.sqrt(0.5 * ((br[1:] - br[:-1]) ** 2).mean())))
        taus.append(m / FPS)
        m *= 2
    return {"label": label, "measurement": mid, "pixel": [i, j], "sigma_mm": float(sd[i, j]),
            "series_mm": [round(float(v), 2) for v in series], "fps": FPS,
            "acf_lags": lags, "acf_pixel": acf_px, "acf_common": acf_cm,
            "allan": {"tau_s": taus, "pixel_mm": ad_px, "roi_mean_mm": ad_roi}}


def cloud():
    """σ(A) por píxel en C01–C05 (cada 10.º frame), binned por régimen y superficie."""
    paths = [sess(m, r) for m in ("C01", "C02", "C03", "C04", "C05") for r in (1, 2, 3)]
    rows = []
    for p, g in prefetch(paths, step=10, window=None):
        z, a, an, e = g["z"], g["a"], g["an"], g["e"]
        H, W = z.shape[1:]
        r, c = Window().slices(H, W)
        wall = torch.zeros(H, W, dtype=torch.bool, device=DEVICE)
        wall[r, c] = True
        tm = table_mask(z, H, W)
        fin = torch.isfinite(e)
        sd = torch.sqrt(torch.where(fin, e, 0.0).pow(2).sum(0) / fin.sum(0))
        amp = torch.nanmedian(a, 0).values
        short = classify(amp, torch.nanmedian(an, 0).values)
        ok = torch.isfinite(sd) & (sd > 0) & (amp > 0)
        for surf, msk in ((0, wall & ok), (1, tm & ok)):
            if msk.sum() >= 200:
                rows.append(torch.stack([amp[msk], sd[msk], short[msk].float(),
                                         torch.full_like(amp[msk], surf)], -1).cpu().numpy())
        print("  nube", p.parent.name, p.name, flush=True)
    X = np.concatenate(rows)
    P1 = json.loads((ROOT / "data/derived/physical_model.json").read_text(encoding="utf-8"))["fits"]["P1"]["params"]
    prm = {k: torch.tensor(v, dtype=torch.float64) for k, v in P1.items()}
    edges = np.logspace(np.log10(30), np.log10(6000), 41)
    groups = {}
    rng = np.random.default_rng(0)
    for s, sname in ((0, "long"), (1, "short")):
        for surf, fname in ((0, "wall"), (1, "table")):
            G = X[(X[:, 2] == s) & (X[:, 3] == surf)]
            if len(G) < 500:
                continue
            bins = []
            for lo, hi in zip(edges[:-1], edges[1:]):
                q = G[(G[:, 0] >= lo) & (G[:, 0] < hi), 1]
                if len(q) >= 50:
                    bins.append([round(float(math.sqrt(lo * hi)), 1), round(float(np.median(q)), 3),
                                 round(float(np.percentile(q, 10)), 3), round(float(np.percentile(q, 90)), 3), int(len(q))])
            samp = G[rng.choice(len(G), min(600, len(G)), replace=False)]
            A = torch.tensor(np.geomspace(max(G[:, 0].min(), 30), G[:, 0].max(), 60), dtype=torch.float64)
            curve = model_sigma(prm, torch.log(A), torch.full_like(A, s), torch.full_like(A, surf), "P1")
            groups[f"{sname}_{fname}"] = {
                "bins": bins, "sample": [[round(float(a), 1), round(float(v), 2)] for a, v, *_ in samp],
                "model": [[round(float(a), 1), round(float(v), 3)] for a, v in zip(A, curve)], "n": int(len(G))}
    return groups


def histogram():
    """Error normalizado por el σ de cada píxel, pared de V03 (10 repeticiones)."""
    edges = np.arange(-5, 5.01, 0.25)
    counts = np.zeros(len(edges) - 1)
    for p, g in prefetch([sess("V03", r) for r in range(1, 11)]):
        e = g["e"]
        fin = torch.isfinite(e)
        sd = torch.sqrt(torch.where(fin, e, 0.0).pow(2).sum(0) / fin.sum(0))
        u = (e / sd)[fin & (sd > 0)].cpu().numpy()
        counts += np.histogram(u, edges)[0]
    dens = counts / counts.sum() / 0.25
    return {"edges": edges.tolist(), "density": dens.tolist()}


def maps():
    p = sess("V03", 1)
    with h5py.File(p / "frames.h5", "r") as f:
        n = int(f["session/committed_frames"][()])
        z = torch.from_numpy(f["frames/z"][:n].astype(np.float32)).to(DEVICE)
        conf = torch.from_numpy(f["frames/confidence"][:n]).to(DEVICE)
        a = torch.from_numpy(f["frames/amplitude"][:n].astype(np.float32)).to(DEVICE)
        an = torch.from_numpy(f["frames/norm_amplitude"][:n].astype(np.float32)).to(DEVICE)
    z[((conf & 1) == 1) | (z <= 0)] = float("nan")
    H, W = z.shape[1:]
    fin = torch.isfinite(z)
    sd = torch.sqrt(torch.nanmean((z - torch.nanmean(z, 0)) ** 2, 0) * n / (n - 1))
    sd[fin.sum(0) < n * 0.9] = float("nan")
    amp = torch.nanmedian(a, 0).values
    short = classify(amp, torch.nanmedian(an, 0).values)
    tm = table_mask(z, H, W)
    r, c = Window().slices(H, W)

    def ds(t, f=2):
        t = t.float()
        return t.reshape(H // f, f, W // f, f).nanmedian(-1).values.nanmedian(1).values

    def q(t, nd=1):
        arr = t.cpu().numpy()
        return [None if not np.isfinite(v) else round(float(v), nd) for v in arr.flatten()]

    return {"H": H // 2, "W": W // 2, "measurement": "V03 rep_01 (1350 mm)",
            "amplitude": q(ds(amp), 0), "sigma_mm": q(ds(sd), 1), "short": q(ds(short.float()), 0),
            "table": q(ds(tm.float()), 0),
            "roi": [r.start // 2, r.stop // 2, c.start // 2, c.stop // 2]}


def main():
    print("cómputo en", describe(), flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    out = {"pixels": [pixel_part("C04", "long"), pixel_part("C02", "short")]}
    print("  píxeles listos", flush=True)
    out["cloud"] = cloud()
    out["histogram"] = histogram()
    out["histogram_stats"] = json.loads((ROOT / "data/derived/error_histogram.json").read_text(encoding="utf-8"))["normalized"]["all"]
    s = pd.read_csv(ROOT / "data/derived/plane_averaging_summary.csv")
    out["averaging"] = [{"id": f"{m}_{rg}", "d": float(g.distance_mm.iloc[0]), "regime": rg,
                         "N": g.N.tolist(), "rmse": [round(v, 3) for v in g.rmse_mean]}
                        for (m, rg), g in s.groupby(["measurement_id", "regime"]) if m.startswith("C")]
    t = pd.read_csv(ROOT / "data/derived/t01_blocks.csv")
    out["thermal"] = {"t_min": t.t_min.round(2).tolist(), "temp_c": t.temp_c.round(3).tolist(),
                      "d_long": (t.depth_long_mm - t.depth_long_mm.iloc[0]).round(3).tolist(),
                      "d_short": (t.depth_short_mm - t.depth_short_mm.iloc[0]).round(3).tolist()}
    (OUT / "ruido_pixel.json").write_text(json.dumps(out), encoding="utf-8")
    (OUT / "ruido_mapas.json").write_text(json.dumps(maps()), encoding="utf-8")
    print("listo:", [(f.name, f.stat().st_size) for f in OUT.iterdir()])


if __name__ == "__main__":
    main()
