"""Per-window feature extraction (219-dim vector).

Constants (channels, autocorrelation lags, frequency bands, sampling rate,
activity threshold) are read from a :class:`PipelineConfig`. A window yields 199
per-window features; the 20 clip-level aggregates that bring the total to 219 are
added in :mod:`radar_har.dataset`. See ``FEATURES.md`` for the full definitions.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import signal as sps, stats

from .config import PipelineConfig


def _channel_features(sig: np.ndarray, fs: float, prefix: str,
                      cfg: PipelineConfig) -> dict:
    n = len(sig)
    mu = float(np.mean(sig))
    std = float(np.std(sig))
    d: dict = {}

    d[f"{prefix}_mean"] = mu
    d[f"{prefix}_std"] = std
    d[f"{prefix}_min"] = float(sig.min())
    d[f"{prefix}_max"] = float(sig.max())
    d[f"{prefix}_median"] = float(np.median(sig))
    d[f"{prefix}_rms"] = float(np.sqrt((sig ** 2).mean()))
    d[f"{prefix}_iqr"] = float(stats.iqr(sig))
    d[f"{prefix}_skew"] = float(stats.skew(sig))
    d[f"{prefix}_kurt"] = float(stats.kurtosis(sig))
    d[f"{prefix}_range"] = float(sig.max() - sig.min())
    d[f"{prefix}_slope"] = float(np.polyfit(np.arange(n), sig, 1)[0])

    diff1 = np.diff(sig)
    d[f"{prefix}_diff_std"] = float(diff1.std())
    d[f"{prefix}_diff_rms"] = float(np.sqrt((diff1 ** 2).mean()))

    cen = sig - mu
    d[f"{prefix}_zcr"] = float((np.diff(np.sign(cen)) != 0).sum()) / n

    denom = float(np.dot(cen, cen))
    if denom > 1e-12:
        ac = np.correlate(cen, cen, mode="full")[n - 1:]
        ac = ac / denom
    else:
        ac = np.zeros(n)
    for lag in cfg.autocorr_lags:
        d[f"{prefix}_ac{lag}"] = float(ac[lag]) if lag < len(ac) else 0.0

    fft_mag = np.abs(np.fft.rfft(cen))
    freqs = np.fft.rfftfreq(n, d=1.0 / fs)
    mag = fft_mag[1:]
    frq = freqs[1:]
    if len(mag) > 0:
        di = int(np.argmax(mag))
        d[f"{prefix}_dom_freq"] = float(frq[di])
        d[f"{prefix}_dom_mag"] = float(mag[di])
        total = float(mag.sum()) + 1e-12
        d[f"{prefix}_spec_centroid"] = float((frq * mag).sum() / total)
        pn = mag / total
        pn = pn[pn > 0]
        d[f"{prefix}_spec_entropy"] = float(-np.sum(pn * np.log(pn + 1e-12)))
        for bi, (flo, fhi) in enumerate(cfg.freq_bands):
            mask = (frq >= flo) & (frq < fhi)
            d[f"{prefix}_band{bi}"] = float((mag[mask] ** 2).sum())
    else:
        for k in ["dom_freq", "dom_mag", "spec_centroid", "spec_entropy",
                  "band0", "band1", "band2"]:
            d[f"{prefix}_{k}"] = 0.0

    h_thresh = mu + 0.5 * std
    pks, props = sps.find_peaks(sig, height=h_thresh, distance=8)
    d[f"{prefix}_n_peaks"] = len(pks)
    d[f"{prefix}_mean_pk_h"] = float(props["peak_heights"].mean()) if len(pks) else 0.0

    return d


def extract_features(win: pd.DataFrame, presence_ratio: float,
                     cfg: PipelineConfig) -> dict:
    """Extract the per-window feature dict for one window."""
    n = len(win)
    if "timestamp" in win.columns:
        t0, t1 = float(win["timestamp"].iloc[0]), float(win["timestamp"].iloc[-1])
        fs = (n - 1) / (t1 - t0) if (t1 - t0) > 0.01 else cfg.target_fs
    else:
        fs = cfg.target_fs

    feats: dict = {"presence_ratio": presence_ratio}
    for ch in cfg.channels:
        if ch in win.columns:
            feats.update(_channel_features(win[ch].values.astype(np.float64), fs, ch, cfg))

    sp = win["speed"].values.astype(np.float64)
    el = win["elevation"].values.astype(np.float64)
    di = win["distance"].values.astype(np.float64)
    z = win["z"].values.astype(np.float64) if "z" in win.columns else el

    abs_sp = np.abs(sp)
    feats["speed_max_abs"] = float(abs_sp.max())
    feats["speed_q90"] = float(np.percentile(abs_sp, 90))
    feats["speed_impulsiveness"] = float(abs_sp.max()) / (float(abs_sp.mean()) + 1e-6)
    feats["speed_active_frac"] = float((abs_sp > cfg.speed_active_threshold).mean())

    el_diff = np.diff(el)
    feats["elevation_diff_rms"] = float(np.sqrt((el_diff ** 2).mean()))
    feats["elevation_diff_std"] = float(el_diff.std())

    z_diff = np.diff(z)
    feats["z_diff_rms"] = float(np.sqrt((z_diff ** 2).mean()))
    feats["z_diff_std"] = float(z_diff.std())

    z_accel = np.diff(z_diff)
    feats["z_accel_std"] = float(z_accel.std())
    feats["z_accel_max"] = float(np.abs(z_accel).max())

    feats["elev_range_over_speed_std"] = (float(el.max() - el.min())
                                          / (float(np.std(sp)) + 1e-3))

    def safe_corr(a, b):
        return (float(np.corrcoef(a, b)[0, 1])
                if np.std(a) > 1e-10 and np.std(b) > 1e-10 else 0.0)

    feats["corr_speed_elev"] = safe_corr(sp, el)
    feats["corr_speed_dist"] = safe_corr(sp, di)

    return feats
