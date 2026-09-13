# The 219-dimensional feature vector

Every window contributes a **199-dimensional** per-window feature vector; **20**
clip-level aggregates (computed once per clip and copied onto each of the clip's
windows) bring the total the classifier sees to **219** features. The counts and
names below were generated directly from the code
(`src/radar_har/feature_extraction.py` + `src/radar_har/dataset.py`), not by hand.

```
per channel (×7):  statistical 13 + temporal 5 + spectral 7 + peak 2  = 27
  → 7 × 27                                                             = 189
activity-specific (speed/z-accel/derived + presence ratio)            =  10
------------------------------------------------------------------------------
per-window subtotal                                                    = 199
clip-level aggregates (10 keys × {max, mean})                          =  20
==============================================================================
TOTAL                                                                  = 219
```

This matches the paper's feature-group sizes (Table IV / §V): statistical 91,
temporal 35, spectral 49, peak 14, activity-specific 10, clip-aggregate 20
(91+35+49+14 = 189 = 7×27). Column order fed to the model is
`sorted(feature_names)` (deterministic).

---

## 1. Channels (7)

Features are computed per channel over each window. A "channel" is one of the
per-frame tracker outputs:

| Channel | Meaning (single tracked detection) |
|---|---|
| `speed` | radial Doppler speed (m/s) |
| `distance` | range to target (m) |
| `elevation` | elevation angle (deg) |
| `azimuth` | azimuth angle (deg) |
| `x`, `y`, `z` | Cartesian target position (m); `z` ≈ vertical |

Sampling rate `fs` for spectral features is estimated per window from the first
and last `timestamp` (falls back to `target_fs = 50 Hz`). Because only
`state == "presence"` frames are kept, the time base is not strictly uniform —
see the caveat at the bottom.

## 2. Per-channel features (27 each → 189)

For a window signal `s` of length `n` (per channel, prefix `<ch>_`). These 27 split
into the paper's four families: **statistical (13)**, **temporal (5)**, **spectral (7)**,
**peak (2)** — marked in the last column.

| Feature | Definition | Family |
|---|---|---|
| `<ch>_mean` | mean of `s` | statistical |
| `<ch>_std` | standard deviation | statistical |
| `<ch>_min` / `<ch>_max` | minimum / maximum | statistical |
| `<ch>_median` | median | statistical |
| `<ch>_rms` | root mean square, √(mean(s²)) | statistical |
| `<ch>_iqr` | inter-quartile range (Q3−Q1) | statistical |
| `<ch>_skew` | skewness | statistical |
| `<ch>_kurt` | excess kurtosis | statistical |
| `<ch>_range` | max − min | statistical |
| `<ch>_slope` | slope of a degree-1 polyfit of `s` vs sample index | statistical |
| `<ch>_diff_std` | std of first difference `Δs` | statistical |
| `<ch>_diff_rms` | RMS of first difference | statistical |
| `<ch>_zcr` | zero-crossing rate of the mean-centred signal (crossings / n) | temporal |
| `<ch>_ac10`, `_ac25`, `_ac50`, `_ac75` | normalized autocorrelation at lags 10/25/50/75 | temporal |
| `<ch>_dom_freq` | frequency of the peak of the magnitude spectrum (DC removed) | spectral |
| `<ch>_dom_mag` | magnitude at that peak | spectral |
| `<ch>_spec_centroid` | spectral centroid, Σ(f·|X|)/Σ|X| | spectral |
| `<ch>_spec_entropy` | spectral entropy of the normalized magnitude spectrum | spectral |
| `<ch>_band0`, `_band1`, `_band2` | band power (Σ|X|²) in 0–0.5, 0.5–2, 2–5 Hz | spectral |
| `<ch>_n_peaks` | number of peaks (height ≥ mean+0.5·std, min distance 8 samples) | peak |
| `<ch>_mean_pk_h` | mean height of those peaks (0 if none) | peak |

Per channel: **13 statistical + 5 temporal + 7 spectral + 2 peak = 27**, so
**27 × 7 = 189** (paper groups: statistical 91, temporal 35, spectral 49, peak 14).

## 3. Activity-specific features (10)

The paper's "activity-specific" group — speed descriptors, vertical-acceleration
statistics, an elevation/speed ratio, two correlations, and the clip presence ratio:

| Feature | Definition |
|---|---|
| `speed_max_abs` | max(\|speed\|) |
| `speed_q90` | 90th percentile of \|speed\| |
| `speed_impulsiveness` | max(\|speed\|) / (mean(\|speed\|) + 1e-6) |
| `speed_active_frac` | fraction of frames with \|speed\| > `speed_active_threshold` (0.05) |
| `z_accel_std` | std of the second difference of `z` (vertical acceleration) |
| `z_accel_max` | max(\|second difference of z\|) |
| `presence_ratio` | (# presence frames) / (# total frames) for the clip |
| `elev_range_over_speed_std` | (elev.max − elev.min) / (std(speed) + 1e-3) |
| `corr_speed_elev` | Pearson corr(speed, elevation), 0 if either is ~constant |
| `corr_speed_dist` | Pearson corr(speed, distance), 0 if either is ~constant |

> Implementation note: `extract_features` also assigns `elevation_diff_rms`,
> `elevation_diff_std`, `z_diff_rms`, `z_diff_std`, but these are **numerically
> identical** to the corresponding per-channel `*_diff_rms` / `*_diff_std` and so
> overwrite (do not add to) the vector — which is why they are not counted here.
> Preserved as-is to keep results bit-identical to the paper.

**Per-window subtotal = 189 + 10 = 199.**

## 4. Clip-level aggregates (20)

For each of these 10 per-window keys, both the **max** and the **mean** across the
clip's windows are computed and appended to every window of that clip
(`clip_max_<key>`, `clip_mean_<key>`):

```
speed_max_abs   speed_std       speed_impulsiveness  speed_active_frac
z_range         z_diff_rms      elevation_diff_rms   distance_range
z_dom_freq      speed_q90
```

10 keys × {max, mean} = **20 features**. These let a window "see" clip-level
context (e.g. the peak speed anywhere in the clip), which the paper notes resolves
within-clip ambiguity.

**Grand total = 199 + 20 = 219.**

---

## Caveat: non-uniform time base

Only `state == "presence"` frames are retained before windowing, so consecutive
samples are not guaranteed to be evenly spaced in real time. Spectral features
(`dom_freq`, `band*`, `spec_*`) and autocorrelation lags are therefore computed on
an approximately-50 Hz grid rather than an exact one. The paper's presence-timing
control experiment (`scripts/presence_timing.py`) quantifies the impact of this
choice (drop-absence vs. zero-hold); it is small.

---

## Regenerating this list

The full sorted list of all 219 feature names can be printed from the code:

```bash
python - <<'PY'
import sys; sys.path.insert(0, "src")
from radar_har import PipelineConfig, get_windows, extract_features
import pandas as pd, numpy as np, glob
cfg = PipelineConfig()
f = sorted(glob.glob("data/people/P06/walk/*.csv"))[0]
df = pd.read_csv(f); pres = df[df["state"] == "presence"].reset_index(drop=True)
wf = [extract_features(w, 1.0, cfg) for w in get_windows(pres, cfg)]
agg = {}
for k in cfg.clip_agg_keys:
    if k in wf[0]:
        vals = [x[k] for x in wf]
        agg[f"clip_max_{k}"] = max(vals); agg[f"clip_mean_{k}"] = np.mean(vals)
names = sorted({**wf[0], **agg})
print(len(names)); [print(n) for n in names]
PY
```
