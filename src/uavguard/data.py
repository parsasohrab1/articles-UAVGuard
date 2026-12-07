"""Public offboard LDV UAV propeller fault dataset (Zenodo)."""
from __future__ import annotations
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data" / "zenodo_ldv"
DOI = "10.5281/zenodo.21203159"
URL = "https://zenodo.org/records/21203159"
LICENSE = "Creative Commons (Zenodo record); see record page"


def _dataset_dir() -> Path:
    nested = DATA / "Full Dataset"
    return nested if nested.exists() else DATA


def list_recordings(data_dir: Path | None = None):
    root = Path(data_dir) if data_dir else _dataset_dir()
    rows = []
    for p in sorted(root.glob("*.xlsx")):
        name = p.stem
        if name.startswith("Healthy"):
            fault, severity, recording = 0, 0, name
        else:
            # F{fault}SV{severity}
            fault = int(name[1])
            severity = int(name.split("SV")[1])
            recording = name
        rows.append(
            {
                "path": p,
                "recording": recording,
                "fault": fault,
                "severity": severity,
                "faulty": int(fault > 0),
            }
        )
    return rows


def load_recording(path: Path) -> np.ndarray:
    df = pd.read_excel(path, header=None)
    return df.to_numpy(dtype=float)


def window_signal(x: np.ndarray, win=400, hop=400):
    """x: (T, C) -> list of windows (win, C)."""
    T = x.shape[0]
    out = []
    for s in range(0, T - win + 1, hop):
        out.append(x[s : s + win])
    return out
