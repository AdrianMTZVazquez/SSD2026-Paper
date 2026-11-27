"""Modelo de ruido en la amplitud cruda: ajuste canónico, validación y figura (GPU).

Uso (desde SSD/):  python -m analysis.amplitude_model

Modelo (ecuación 1 del manuscrito)::

    ln σ = α + β · ln A          A: amplitud cruda (canal ``amplitude``) del frame

1. Ajuste en C01–C05 (ROI de pared, cada 5.º frame): mínimos cuadrados de
   ln σ_píxel contra ln A_píxel (mediana temporal), un solo ajuste para ambos
   regímenes. Después se corrige α para que el error normalizado con la amplitud
   de CADA frame tenga SD = 1 en C. Error estándar por bootstrap de sesiones.
   También se ajusta un β por régimen (sólo para reportarlo).
2. Validación en V01–V04 (sin reajustar), en la pared por régimen y en la mesa
   negra: σ medido = mediana sobre píxeles de la SD temporal; σ predicho =
   mediana sobre píxeles de sqrt(media temporal de σ²). Se compara con el
   modelo anterior (distancia por régimen, ``DistanceRegimeModel``).
3. Figura σ contra A (log-log) con C, V y la mesa.

Escribe data/derived/amplitude_model.json y manuscript/figures/fig_sigma_amplitude.pdf.
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

from itof_acquisition.config import PROTOCOL  # noqa: E402
from itof_acquisition.planner import measurement_path  # noqa: E402

from .gpu import DEVICE, classify, describe, prefetch, sigma_distance_regime  # noqa: E402
from .paper_figures import C_LONG, C_SHORT, COL_W, FIG, INK2  # noqa: E402
from .quicklook import Window  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "derived" / "amplitude_model.json"
C_TABLE = "#555555"
N_BOOT = 2000
V_REPS_FIG = 10


def sessions(mids):
    return [measurement_path(ROOT / "data", PROTOCOL[m]) / f"rep_{r:02d}"
            for m in mids for r in range(1, PROTOCOL[m].repetitions + 1)]


def pixel_stats(e: torch.Tensor, a: torch.Tensor, an: torch.Tensor):
    m = torch.isfinite(e)
    sd = torch.sqrt(torch.where(m, e, 0.0).pow(2).sum(0) / m.sum(0))
    amp = torch.nanmedian(a, 0).values
    short = classify(amp, torch.nanmedian(an, 0).values)
    return sd, amp, short


def sigma_pred(a: torch.Tensor, ln_c: float, beta: float) -> torch.Tensor:
    return torch.exp(ln_c + beta * torch.log(torch.clamp(a, min=1.0)))


# ---------------------------------------------------------------- ajuste en C
def fit_characterization():
    per_session, pts, raw = [], [], []
    for _, g in prefetch(sessions(("C01", "C02", "C03", "C04", "C05")), step=5):
        sd, amp, short = pixel_stats(g["e"], g["a"], g["an"])
        ok = torch.isfinite(sd) & (sd > 0) & (amp > 0)
        x, y = torch.log(amp[ok]).double(), torch.log(sd[ok]).double()
        X = torch.stack([torch.ones_like(x), x], -1)
        per_session.append((X.T @ X, X.T @ y))
        s = short[ok]
        Xr = torch.stack([(~s).double(), x * (~s), s.double(), x * s], -1)
        pts.append((x.cpu(), y.cpu(), s.cpu(), Xr.T @ Xr, Xr.T @ y))
        raw.append({k: g[k].cpu() for k in ("a", "e")})
    xtx = sum(p[0] for p in per_session)
    xty = sum(p[1] for p in per_session)
    alpha, beta = torch.linalg.solve(xtx, xty).tolist()
    # bootstrap de sesiones (con reemplazo)
    rng = np.random.default_rng(0)
    A = torch.stack([p[0] for p in per_session]).cpu().numpy()
    B = torch.stack([p[1] for p in per_session]).cpu().numpy()
    boot = []
    for _ in range(N_BOOT):
        idx = rng.integers(0, len(A), len(A))
        boot.append(np.linalg.solve(A[idx].sum(0), B[idx].sum(0)))
    boot = np.array(boot)
    x = torch.cat([p[0] for p in pts]).numpy()
    y = torch.cat([p[1] for p in pts]).numpy()
    s = torch.cat([p[2] for p in pts]).numpy()
    r2 = 1 - np.var(y - (alpha + beta * x)) / np.var(y)
    coef_r = torch.linalg.solve(sum(p[3] for p in pts), sum(p[4] for p in pts)).tolist()
    # corrección de escala con la amplitud de cada frame
    num = den = 0.0
    for r in raw:
        a, e = r["a"].to(DEVICE), r["e"].to(DEVICE)
        sp = sigma_pred(a, alpha, beta)
        ok = torch.isfinite(e)
        num += float((e[ok].double() ** 2 / sp[ok].double() ** 2).sum())
        den += int(ok.sum())
    log_scale = 0.5 * math.log(num / den)
    amp_all = np.exp(x)
    fit = {"alpha_pixel_fit": alpha, "beta": beta, "log_scale": log_scale, "ln_c": alpha + log_scale,
           "se_alpha": float(boot[:, 0].std()), "se_beta": float(boot[:, 1].std()),
           "r2_log_pixels": float(r2), "n_pixels": int(len(x)), "n_sessions": len(per_session),
           "amp_range_p0p5_p99p5": [float(np.percentile(amp_all, 0.5)), float(np.percentile(amp_all, 99.5))],
           "beta_by_regime": {"long": coef_r[1], "short": coef_r[3]},
           "amp_median_by_regime": {"long": float(np.median(amp_all[~s])), "short": float(np.median(amp_all[s]))}}
    curve_c = binned(x, y, s)
    return fit, curve_c


def binned(x, y, s, edges=np.linspace(np.log(20), np.log(6000), 32), min_n=150):
    out = {}
    for reg, m in (("long", ~s), ("short", s), ("all", np.ones_like(s, dtype=bool))):
        rows = []
        for lo, hi in zip(edges[:-1], edges[1:]):
            k = m & (x >= lo) & (x < hi)
            if k.sum() >= min_n:
                rows.append((float(np.exp(np.median(x[k]))), float(np.exp(np.median(y[k]))), int(k.sum())))
        out[reg] = rows
    return out


# ------------------------------------------------------------ validación en V
def table_mask(z: torch.Tensor, H: int, W: int) -> torch.Tensor:
    r, c = Window().slices(H, W)
    zmed = torch.nanmedian(z, 0).values
    zwall = torch.nanmedian(zmed[r, c])
    rows = torch.arange(H, device=z.device)[:, None].expand(H, W)
    return (rows >= 200) & (zmed < zwall - 25) & torch.isfinite(zmed)


def validate(fit):
    ln_c, beta = fit["ln_c"], fit["beta"]
    cases, fig_pts = {}, {"wall_x": [], "wall_y": [], "wall_s": [], "table_x": [], "table_y": []}
    for mid in ("V01", "V02", "V03", "V04"):
        spec = PROTOCOL[mid]
        acc = {}
        for i, (_, g) in enumerate(prefetch(sessions((mid,)), window=None)):
            z, a, an, e = g["z"], g["a"], g["an"], g["e"]
            H, W = z.shape[1:]
            r, c = Window().slices(H, W)
            wall = torch.zeros(H, W, dtype=torch.bool, device=DEVICE)
            wall[r, c] = True
            sd, amp, short = pixel_stats(e, a, an)
            sp = sigma_pred(a, ln_c, beta)
            sp = torch.sqrt(torch.nanmean(torch.where(torch.isfinite(e), sp, float("nan")) ** 2, 0))
            sd_dist = sigma_distance_regime(a, an, z)
            sd_dist = torch.sqrt(torch.nanmean(sd_dist ** 2, 0))
            tmask = table_mask(z, H, W)
            for key, m in (("long", wall & ~short), ("short", wall & short), ("table", tmask)):
                if m.sum() < 200:
                    continue
                d = acc.setdefault(key, {"obs": [], "pred": [], "dist": [], "amp": [], "pct_short": []})
                d["obs"].append(float(sd[m].median()))
                d["pred"].append(float(sp[m].median()))
                d["dist"].append(float(sd_dist[m].median()))
                d["amp"].append(float(amp[m].median()))
                d["pct_short"].append(float(100 * short[m].float().mean()))
            if i < V_REPS_FIG:
                ok = torch.isfinite(sd) & (sd > 0) & (amp > 0)
                for key, m in (("wall", wall & ok), ("table", tmask & ok)):
                    fig_pts[f"{key}_x"].append(torch.log(amp[m]).cpu().numpy())
                    fig_pts[f"{key}_y"].append(torch.log(sd[m]).cpu().numpy())
                    if key == "wall":
                        fig_pts["wall_s"].append(short[m].cpu().numpy())
        for key, d in acc.items():
            obs, pred, dist = np.mean(d["obs"]), np.mean(d["pred"]), np.mean(d["dist"])
            cases[f"{mid}_{key}"] = {"measurement_id": mid, "region": "table" if key == "table" else "wall",
                                     "regime": key if key != "table" else "mixed",
                                     "distance_mm": spec.nominal_distance_mm, "n_sessions": len(d["obs"]),
                                     "sigma_obs_mm": obs, "sigma_obs_sd_mm": float(np.std(d["obs"], ddof=1)),
                                     "sigma_pred_mm": pred, "error_pct": 100 * (obs / pred - 1),
                                     "sigma_distance_model_mm": dist, "error_distance_model_pct": 100 * (obs / dist - 1),
                                     "median_amplitude": float(np.mean(d["amp"])),
                                     "pct_short": float(np.mean(d["pct_short"]))}
        print(f"  {mid}: " + ", ".join(f"{k.split('_', 1)[1]} {v['sigma_obs_mm']:.2f}/{v['sigma_pred_mm']:.2f} "
                                       f"({v['error_pct']:+.1f} %; dist {v['error_distance_model_pct']:+.1f} %)"
                                       for k, v in cases.items() if k.startswith(mid)), flush=True)
    wx, wy, ws = (np.concatenate(fig_pts[k]) for k in ("wall_x", "wall_y", "wall_s"))
    tx, ty = np.concatenate(fig_pts["table_x"]), np.concatenate(fig_pts["table_y"])
    return cases, binned(wx, wy, ws), binned(tx, ty, np.zeros_like(tx, dtype=bool))["all"]


# ------------------------------------------------------------------- figura
def figure(fit, curve_c, curve_v, curve_t):
    fig, ax = plt.subplots(figsize=(COL_W, 2.55))
    for reg, color in (("long", C_LONG), ("short", C_SHORT)):
        if curve_c[reg]:
            x, y, _ = zip(*curve_c[reg])
            ax.plot(x, y, "o", ms=3.2, color=color, label=f"{reg}, characterization")
        if curve_v[reg]:
            x, y, _ = zip(*curve_v[reg])
            ax.plot(x, y, "o", ms=3.6, mfc="none", mew=0.8, color=color, label=f"{reg}, validation")
    if curve_t:
        x, y, _ = zip(*curve_t)
        ax.plot(x, y, "D", ms=3.0, mfc="none", mew=0.8, color=C_TABLE, label="dark table, validation")
    lo, hi = fit["amp_range_p0p5_p99p5"]
    aa = np.geomspace(min(lo, 20), max(hi, 6000), 50)
    ax.plot(aa, np.exp(fit["ln_c"] + fit["beta"] * np.log(aa)), color=INK2, lw=1.0, ls=(0, (4, 2)),
            label=fr"model, $\beta={fit['beta']:.2f}$")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Raw amplitude of the pixel")
    ax.set_ylabel("Temporal noise (mm)")
    ax.grid(True, which="major", lw=0.3, color="#dddddd")
    ax.legend(frameon=False, fontsize=5.8, loc="upper right", handlelength=1.4)
    fig.tight_layout()
    fig.savefig(FIG / "fig_sigma_amplitude.pdf")
    plt.close(fig)


def main() -> None:
    print("cómputo en", describe(), flush=True)
    t0 = time.time()
    fit, curve_c = fit_characterization()
    print(f"ajuste ({time.time() - t0:.0f} s):", json.dumps({k: v for k, v in fit.items()}), flush=True)
    cases, curve_v, curve_t = validate(fit)
    figure(fit, curve_c, curve_v, curve_t)
    wall = [v for v in cases.values() if v["region"] == "wall"]
    table = [v for v in cases.values() if v["region"] == "table"]
    out = {"device": describe(), "fit": fit, "validation": cases,
           "summary": {"wall_max_abs_error_pct": max(abs(v["error_pct"]) for v in wall),
                       "wall_max_abs_error_distance_model_pct": max(abs(v["error_distance_model_pct"]) for v in wall),
                       "table_max_abs_error_pct": max(abs(v["error_pct"]) for v in table),
                       "table_max_abs_error_distance_model_pct": max(abs(v["error_distance_model_pct"]) for v in table)},
           "curves": {"characterization": curve_c, "validation_wall": curve_v, "validation_table": curve_t}}
    OUT.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out["summary"], indent=1), f"\nlisto en {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
