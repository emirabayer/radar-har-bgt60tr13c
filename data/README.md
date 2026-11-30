# Dataset — anonymized BGT60TR13C HAR recordings

> ## Availability
>
> **The dataset is included in this repository at `data/people/` and is released under
> [CC BY 4.0](../LICENSE-DATA)**, separately from the MIT-licensed code.
>
> This page documents the format. The pipeline reads the dataset from `data/people/`
> by default (or point `--data-dir` / the `RADAR_HAR_DATA` environment variable
> elsewhere).

## Layout

```
data/people/<subject>/<activity>/<timestamp>.csv
```

- **Subjects:** 17, anonymized as `P01`–`P17`. Real names are **not** included; the
  name↔ID map is a private file that is never published.
- **Activities (6):** `jump`, `run`, `sit_stand`, `squat`, `stand_still`, `walk`.
- **Clips:** ~60 CSVs per subject (one CSV = one recording/clip); 1026 clips total.
  The five-class benchmark (squat excluded) uses 844 clips after the presence-frame
  quality filter (`min_pres_frames = 40`).

## What is in a CSV (one clip)

Each row is one radar **frame** carrying a single tracked detection produced by the
Infineon on-chip tracker (≈50 Hz). This is the sensor's processed point-target
output, **not** raw ADC / I-Q data.

| Column | Units | Meaning |
|---|---|---|
| `frame_id` | – | frame index within the clip |
| `timestamp` | s | time since clip start |
| `x`, `y`, `z` | m | Cartesian target position (`z` ≈ vertical) |
| `distance` | m | range to target |
| `azimuth` | deg | azimuth angle |
| `elevation` | deg | elevation angle |
| `speed` | m/s | radial Doppler speed |
| `state` | – | `presence` or absence; only `presence` frames are used |

## Sensor & collection

- **Sensor:** Infineon **BGT60TR13C**, a 60 GHz FMCW radar. Datasheet is *not*
  redistributed here (vendor copyright); see Infineon's site (link in the paper).
- **Placement:** fixed indoor placement; single subject per clip.

## Ethics & consent

All participants were adult volunteers who provided informed consent prior to
recording, including consent to the public release of their anonymized data. Only
non-invasive 60 GHz radar detections were recorded; no video, audio, or other directly
identifying information was collected, and the data were anonymized prior to analysis.
No institutional ethics-committee review was obtained prior to data collection. Given
the non-invasive sensing modality, the absence of directly identifying information, and
the voluntary informed-consent procedure, the study was conducted as minimal-risk
research. The anonymized dataset is released publicly under CC BY 4.0; the private
name-to-ID map is retained by the authors and is not part of this release.
