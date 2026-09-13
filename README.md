# Cross-Subject HAR on an Affordable 60 GHz FMCW Radar (Infineon BGT60TR13C)

**A Presence-Aware Feature Pipeline and Classical Machine-Learning Benchmark**

Reference implementation and dataset for the IEEE ICCE 2027 paper. This repository
lets you reproduce the paper's headline leave-one-subject-out (LOSO) results from
the anonymized radar recordings with a single command.

> **Abstract.** Millimetre-wave radar offers an attractive path to ambient human
> activity recognition (HAR): private, lighting-independent, and device-free. Most
> work relies on expensive MIMO arrays producing dense point clouds and evaluates on
> very few subjects with per-clip random splits that inflate accuracy. We present a
> HAR dataset and benchmark on the affordable Infineon **BGT60TR13C**, a 60 GHz FMCW
> chip streaming one tracked detection per frame at ≈50 Hz, spanning **17 subjects**
> and six activity classes under a fixed indoor placement. Our presence-aware
> windowed pipeline extracts a **219-dimensional** vector per window from seven
> channels plus clip-level aggregates that resolve within-clip ambiguity. Ablating
> all 15 subsets of a four-classifier pool (LightGBM, XGBoost, Random Forest, Extra
> Trees) shows a single classifier matches or exceeds the full soft-voting ensemble,
> so we report **Random Forest** as primary. Under LOSO on a five-class benchmark
> (excluding squat) it achieves **91.59% clip accuracy** and **91.5% macro F1**; for
> the full six-class task we report **82.23%** plus a physics-based analysis of how
> cross-subject variability in elevation-excursion amplitude constrains squat
> recognition on a single-target radial-Doppler sensor.

## Authors

Emir Arda Bayer\*, Eren Polat\*, Pınar Eliş\*, Kaan Ata Uğur\*, Mehmet Efe Çaycı\*,
Kaan Ermertcan\* (\*equal contribution), Mehmet Alper Kutay† — Dept. of Electrical and
Electronics Engineering, Bilkent University, Ankara, Türkiye; Hasaan Ijaz‡ — Beko
Corporate, Türkiye. This work was conducted with Beko Corporate.

## Results (this repo, reproduced)

| Benchmark | Model | Clip accuracy | Macro F1 | Command |
|---|---|---:|---:|---|
| 5-class (no squat) | Random Forest, 600 trees | **91.59%** | 91.5% | `make reproduce` |
| 6-class | Random Forest, 600 trees | 82.23%\* | — | `make six` |

Per-class (5-class LOSO, 844 clips): Jump P/R/F1 0.87/0.81/0.84 · Run 0.96/0.94/0.95 ·
Sit/Stand 0.91/0.94/0.93 · Stand-Still 0.89/0.93/0.91 · Walk 0.94/0.96/0.95. Per-fold
accuracy mean 91.5%, std ≈6.3%, range 80–100% (3 folds at 100%).

\* The six-class number is from the same canonical RF with squat included; run
`make six` to regenerate it. Exact macro-F1 can vary by ±0.1 pp with the
scikit-learn version (see *Reproducibility* below).

## Getting started

### 1. Install

```bash
python -m pip install -r requirements.txt   # pinned; Python 3.11–3.14
# or: conda env create -f environment.yml && conda activate radar-har
# LightGBM/XGBoost are only needed for the ensemble-ablation study.
```

### 2. Data

> **The dataset is not yet publicly available.** It will be released only after any
> required institutional review or authorization concerning data sharing has been
> completed (see [Ethics & consent](#ethics--consent)). This repository currently
> contains the **code only**.

Once released, the data go in `data/people/` as `<subject>/<activity>/<clip>.csv`
(17 subjects `P01`–`P17`, six activities, ~60 clips each). See
[`data/README.md`](data/README.md) for the CSV format and sensor details. Until then,
the commands below run only if you have the dataset locally at that path (or point
`--data-dir` / `RADAR_HAR_DATA` elsewhere).

### 3. Reproduce the headline five-class LOSO result

*(Requires the dataset — see the note above.)*

```bash
python scripts/reproduce_results.py          # or:  make reproduce
```

This runs the canonical Random Forest LOSO pipeline and writes:

- `results/canonical_rf_predictions_fiveclass.csv` — per-clip predictions + probabilities
- `results/confusion_matrix_fiveclass.png` — row-normalized confusion matrix
- the main results table (per-class P/R/F1, overall/macro/per-fold) to stdout

Runtime: ≈2–3 minutes on a modern multi-core laptop.

The single exact command behind the 91.59% number:

```bash
python scripts/canonical_rf_loso.py --data-dir data/people --classes five
```

## The pipeline

```
data/people/<subject>/<activity>/<clip>.csv   one CSV = one clip (single-target track, ≈50 Hz)
   → keep presence frames (≥40)               quality filter
   → sliding windows (size 100, stride 25)
   → 219-dim features per window              7 channels × 27 stats + extras + 20 clip aggregates
   → per-fold StandardScaler                  fit on train subjects only
   → Random Forest (600 trees, seed 42)
   → clip prob = mean of its windows' probs; pred = argmax
   → 17-fold LOSO (leave one subject out)     → tables + confusion matrix
```

Full feature definitions: [`FEATURES.md`](FEATURES.md).

## Repository layout

```
src/radar_har/           importable library
  config.py              PipelineConfig + global seed
  windowing.py           sliding-window segmentation
  feature_extraction.py  219-dim per-window features
  dataset.py             load clips → window records (+ clip aggregates)
  classifiers.py         Random Forest (+ 4-model pool for ablation)
  loso_evaluation.py     LOSO loop: canonical RF + ensemble ablation
  reporting.py           results table + confusion-matrix figure
  legacy.py              module-level API used by scripts/analysis/
scripts/
  reproduce_results.py   ← one-command entry point
  canonical_rf_loso.py   ← headline 5-/6-class result + figure
  ensemble_ablation.py   4-model, 15-subset ablation (needs lightgbm+xgboost)
  analysis/              supplementary studies (sweeps, confounds, significance…)
configs/default.yaml     canonical settings, documented
data/people/             anonymized dataset (CC BY 4.0)
results/                 generated outputs (gitignored)
FEATURES.md              the 219-dim feature vector, itemized
```

`scripts/analysis/` contains the paper's robustness studies (RF tree sweep, feature-group
ablation, dataset ledger, position-confound test, presence-timing/threshold sweeps,
squat physics, efficiency, nested LOSO, significance tests). Two of them
(`nested_loso.py`, `review_round_c.py`) additionally need the private subject-ID map and
are maintainer-only; all others run on the shipped anonymized data. Point any script at a
different dataset with `--data-dir` or the `RADAR_HAR_DATA` environment variable.

## Reproducibility

A global seed (42) is set for NumPy/Python and every estimator (`random_state=42`).
LOSO folds are deterministic (subjects sorted). For strict single-thread determinism,
pass `--jobs 1`.

**scikit-learn version matters.** The Random Forest implementation changes slightly
between scikit-learn releases, which nudges a handful of borderline clips. Verified here
with **scikit-learn 1.9.1 on Python 3.14**: five-class **91.59% (773/844)** — identical
to the paper's headline — with **6 of 844** clips predicted differently from the
original run (3 flip right, 3 flip wrong, net zero), so per-class F1 and the confusion
matrix differ by ≈0.1–2 pp per cell (e.g. jump→stand-still 10.5% here vs 8.7% in the
paper), and macro-F1 is 91.53% vs 91.56%. Six-class here is **82.53% (836/1013)** vs the
paper's 82.23% (833/1013). To reproduce the paper's exact secondary numbers, pin the
scikit-learn version used for the paper (see [`requirements.txt`](requirements.txt));
the headline five-class accuracy is stable regardless.

## Dataset description

17 subjects, 6 activities (`jump`, `run`, `sit_stand`, `squat`, `stand_still`, `walk`),
Infineon BGT60TR13C 60 GHz FMCW radar, fixed indoor placement, one tracked detection per
frame (x, y, z, distance, azimuth, elevation, speed, presence state). See
[`data/README.md`](data/README.md).

## Ethics & consent

All participants were adult volunteers who provided informed consent prior to
recording, including consent to the public release of their anonymized data. Only
non-invasive 60 GHz radar detections were recorded; no video, audio, or other directly
identifying information was collected, and the data were anonymized prior to analysis.
No institutional ethics-committee review was obtained prior to data collection. Given
the non-invasive sensing modality, the absence of directly identifying information, and
the voluntary informed-consent procedure, the study was conducted as minimal-risk
research. **The dataset will not be publicly released until any required institutional
review or authorization concerning data sharing has been completed.**

## License

- **Code:** MIT — see [`LICENSE`](LICENSE).
- **Dataset:** not yet released. When released, it will be licensed CC BY 4.0 —
  see [`LICENSE-DATA`](LICENSE-DATA).

The Infineon BGT60TR13C datasheet is *not* redistributed here (vendor copyright); see
Infineon's site.

## Citation

```bibtex
@inproceedings{TODO_bibkey,
  title     = {Cross-Subject Human Activity Recognition on an Affordable 60~GHz FMCW
               Radar Sensor: A Presence-Aware Feature Pipeline and Classical
               Machine-Learning Benchmark},
  author    = {Bayer, Emir Arda and Polat, Eren and Eli{\c{s}}, P{\i}nar and
               U{\u{g}}ur, Kaan Ata and {\c{C}}ayc{\i}, Mehmet Efe and
               Ermertcan, Kaan and Kutay, Mehmet Alper and Ijaz, Hasaan},
  booktitle = {Proc. IEEE International Conference on Consumer Electronics (ICCE)},
  year      = {2027},
  doi       = {TODO},
  pages     = {TODO}
}
```
