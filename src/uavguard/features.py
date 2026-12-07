"""Time/frequency features for vibration windows."""
from __future__ import annotations
import numpy as np


def window_features(windows: list[np.ndarray]) -> np.ndarray:
    feats = []
    for w in windows:
        # use channel 0 as primary vibrometer channel; also rms of all
        sig = w[:, 0]
        sig = sig - sig.mean()
        rms = np.sqrt(np.mean(sig**2)) + 1e-12
        kurt = np.mean((sig / rms) ** 4)
        skew = np.mean((sig / rms) ** 3)
        crest = np.max(np.abs(sig)) / rms
        shape = rms / (np.mean(np.abs(sig)) + 1e-12)
        # spectrum
        spec = np.abs(np.fft.rfft(sig)) ** 2
        spec = spec / (spec.sum() + 1e-12)
        n_bands = 20
        edges = np.linspace(0, len(spec), n_bands + 1).astype(int)
        bands = [np.log(spec[edges[i] : edges[i + 1]].sum() + 1e-12) for i in range(n_bands)]
        dom = float(np.argmax(spec))
        centroid = float(np.sum(np.arange(len(spec)) * spec))
        ch_rms = np.sqrt((w**2).mean(0))
        feats.append(
            [np.log(rms), kurt, skew, crest, shape, dom, centroid, *bands, *ch_rms.tolist()]
        )
    return np.asarray(feats, dtype=float)
