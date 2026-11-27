"""Compara mapas por píxel entre dos grupos de repeticiones de una misma medición.

Uso (desde SSD/):

    python -m analysis.compare_states V04 --a 1 17 18 19 47 48 49 50 --b 8 9 10 12 13 14 15 16

Salidas en ``data/derived/compare_states/``:
    <ID>_A_vs_B.png   mapas σ temporal, Z, amplitud y cocientes B/A
    <ID>_A_vs_B.csv   resumen numérico (ventana central, imagen completa, bandas)

Sólo lee ``data/raw``.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import h5py
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from itof_acquisition.config import PROTOCOL  # noqa: E402
from itof_acquisition.planner import measurement_path  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "data" / "derived" / "compare_states"
WINDOW = (slice(92, 172), slice(126, 226))  # misma ventana que quicklook (±40 x ±50 px)


def session_maps(session: Path) -> dict[str, np.ndarray]:
    with h5py.File(session / "frames.h5", "r") as f:
        n = int(f["session/committed_frames"][()])
        z = f["frames/z"][:n].astype(float)
        amp = f["frames/amplitude"][:n].astype(float)
    z[z <= 0] = np.nan
    return {"z_mean": np.nanmean(z, 0), "z_sigma": np.nanstd(z, 0), "amp_mean": amp.mean(0)}


def group_maps(measurement_id: str, reps: list[int]) -> dict[str, np.ndarray]:
    base = measurement_path(ROOT / "data", PROTOCOL[measurement_id])
    maps = [session_maps(base / f"rep_{r:02d}") for r in reps]
    return {k: np.nanmean([m[k] for m in maps], 0) for k in maps[0]}


def summarize(a: dict, b: dict) -> pd.DataFrame:
    rows = []
    for key in ("z_mean", "z_sigma", "amp_mean"):
        for region, sl in (("ventana", WINDOW), ("imagen", (slice(None), slice(None)))):
            va, vb = np.nanmedian(a[key][sl]), np.nanmedian(b[key][sl])
            rows.append({"variable": key, "region": region, "A": va, "B": vb, "B_minus_A": vb - va, "B_over_A": vb / va})
    ratio, dz = b["z_sigma"] / a["z_sigma"], b["z_mean"] - a["z_mean"]
    for axis, name in ((0, "fila"), (1, "columna")):
        size = ratio.shape[axis]
        for i, start in enumerate(range(0, size, size // 8)):
            sl = (slice(start, start + size // 8), slice(None)) if axis == 0 else (slice(None), slice(start, start + size // 8))
            rows.append({"variable": "banda", "region": f"{name}_{i}", "B_over_A": np.nanmedian(ratio[sl]),
                         "B_minus_A": np.nanmedian(dz[sl])})
    return pd.DataFrame(rows)


def plot(a: dict, b: dict, title: str, path: Path) -> None:
    fig, ax = plt.subplots(2, 3, figsize=(15, 8))
    def show(axx, im, t, cmap="viridis", lim=None):
        h = axx.imshow(im, cmap=cmap, vmin=lim[0] if lim else None, vmax=lim[1] if lim else None)
        axx.set_title(t)
        plt.colorbar(h, ax=axx, fraction=0.035)
        axx.add_patch(plt.Rectangle((WINDOW[1].start, WINDOW[0].start), WINDOW[1].stop - WINDOW[1].start,
                                    WINDOW[0].stop - WINDOW[0].start, fill=False, ec="w", lw=1))
    show(ax[0, 0], a["z_sigma"], "σ temporal A (mm)", lim=(0, 20))
    show(ax[0, 1], b["z_sigma"], "σ temporal B (mm)", lim=(0, 20))
    show(ax[0, 2], b["z_sigma"] / a["z_sigma"], "σ_B / σ_A", "RdBu_r", (0.5, 1.5))
    show(ax[1, 0], a["amp_mean"], "amplitud A", "gray", (0, np.nanpercentile(a["amp_mean"], 99)))
    show(ax[1, 1], b["z_mean"] - a["z_mean"], "Z_B − Z_A (mm)", "RdBu_r", (-6, 6))
    show(ax[1, 2], b["amp_mean"] / a["amp_mean"], "amp_B / amp_A", "RdBu_r", (0.9, 1.1))
    fig.suptitle(title, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(path, dpi=100)
    plt.close(fig)


def compare(measurement_id: str, reps_a: list[int], reps_b: list[int]) -> pd.DataFrame:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    a, b = group_maps(measurement_id, reps_a), group_maps(measurement_id, reps_b)
    stem = OUT_DIR / f"{measurement_id}_A_vs_B"
    plot(a, b, f"{measurement_id}  A = reps {reps_a}   B = reps {reps_b}", stem.with_suffix(".png"))
    df = summarize(a, b)
    df.insert(0, "measurement_id", measurement_id)
    df["reps_A"], df["reps_B"] = " ".join(map(str, reps_a)), " ".join(map(str, reps_b))
    df.to_csv(stem.with_suffix(".csv"), index=False)
    print(f"-> {stem.with_suffix('.png')}\n-> {stem.with_suffix('.csv')}")
    return df


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("measurement_id")
    p.add_argument("--a", type=int, nargs="+", required=True)
    p.add_argument("--b", type=int, nargs="+", required=True)
    args = p.parse_args()
    print(compare(args.measurement_id, args.a, args.b).round(3).to_string())
