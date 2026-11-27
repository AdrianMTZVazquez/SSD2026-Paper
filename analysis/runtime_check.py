"""Verifica la aplicabilidad en tiempo real del mapa de incertidumbre.

Uso (desde SSD/):  python -m analysis.runtime_check

1. Concordancia de la clasificación de exposición con UN frame contra la
   mediana de 60 frames, en todas las sesiones de validación con exposición mixta
   (V03) y en una sesión por cada otra distancia.
2. Tiempo de ``noise_map`` por frame (imagen completa 352x264) en este equipo.

Escribe data/derived/runtime_check.json.
"""

from __future__ import annotations

import json
import platform
import time
from pathlib import Path

import h5py
import numpy as np

from itof_acquisition.config import PROTOCOL
from itof_acquisition.noise_model import classify_exposure, noise_map
from itof_acquisition.planner import measurement_path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "derived" / "runtime_check.json"


def cpu_name() -> str:
    try:
        import subprocess
        out = subprocess.run(["powershell", "-NoProfile", "-Command", "(Get-CimInstance Win32_Processor).Name"],
                             capture_output=True, text=True, timeout=20)
        return out.stdout.strip() or platform.processor()
    except Exception:  # noqa: BLE001
        return platform.processor()


def session_agreement(path: Path) -> dict:
    with h5py.File(path / "frames.h5", "r") as f:
        n = int(f["session/committed_frames"][()])
        a = f["frames/amplitude"][:n].astype(np.float32)
        an = f["frames/norm_amplitude"][:n].astype(np.float32)
        conf = f["frames/confidence"][:n]
    ref = classify_exposure(np.median(a[:60], 0), np.median(an[:60], 0))
    agree = []
    for k in range(n):
        valid = (conf[k] & 1) == 0
        agree.append(float((classify_exposure(a[k], an[k]) == ref)[valid].mean()))
    return {"frames": n, "pct_short": float(100 * ref.mean()),
            "agreement_mean": float(np.mean(agree)), "agreement_min": float(np.min(agree))}


def timing(path: Path, repeats: int = 5) -> dict:
    with h5py.File(path / "frames.h5", "r") as f:
        n = int(f["session/committed_frames"][()])
        a = f["frames/amplitude"][:n].astype(np.float32)
        an = f["frames/norm_amplitude"][:n].astype(np.float32)
        z = f["frames/z"][:n]
        conf = f["frames/confidence"][:n]
    times = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        for k in range(n):
            noise_map(a[k], an[k], z[k], confidence=conf[k])
        times.append((time.perf_counter() - t0) / n * 1000)
    return {"ms_per_frame_median": float(np.median(times)), "ms_per_frame_min": float(np.min(times)),
            "image_shape": list(a.shape[1:]), "frames": n, "repeats": repeats}


def main() -> None:
    v03 = measurement_path(ROOT / "data", PROTOCOL["V03"])
    mixed = [session_agreement(v03 / f"rep_{r:02d}") for r in range(1, PROTOCOL["V03"].repetitions + 1)]
    others = {mid: session_agreement(measurement_path(ROOT / "data", PROTOCOL[mid]) / "rep_01")
              for mid in ("V01", "V02", "V04")}
    t = timing(v03 / "rep_25")
    out = {"v03_sessions": len(mixed),
           "v03_agreement_mean": float(np.mean([m["agreement_mean"] for m in mixed])),
           "v03_agreement_min": float(np.min([m["agreement_min"] for m in mixed])),
           "other_distances": others, "timing": t, "cpu": cpu_name(),
           "python": platform.python_version(), "numpy": np.__version__,
           "camera_frame_period_ms": 1000 / 7.04}
    out["timing"]["fraction_of_frame_period"] = t["ms_per_frame_median"] / out["camera_frame_period_ms"]
    OUT.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
