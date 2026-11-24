# Stage A vs Stage B Benchmark Report (Original 23 Stage A Floorplans)

- **Generated**: 2026-11-19 09:12:01 UTC
- **Checkout**: `/home/pardhu/temperature-predictor-preview` (branch `stage-b-web-integration`)
- **Stage B Model SHA-256**: `db1b49992c8a11b95c85a98be861b95502b00b0d3ec680709778236484d9ae80` (`11,197` bytes, `Lasso alpha=0.001`)
- **Compatible Stage A Floorplans**: `23 / 23` (Excluded: `0`)
- **Evaluated Workloads**: `460` genuine HotSpot validation workloads (`20` per floorplan, `3,680` core predictions)

## 1. Compatibility & Ground-Truth Audit

- **Geometry & Topology**: All **23/23** original Stage A floorplans (`Style_1/fp_001` through `Style_4/fp_010`) pass `stage_b.ml.data.validate_geometry` with zero modifications: each has 8 active cores (`Core_0_L0`–`Core_7_L0`), exactly 2 Big `4×4 mm` cores and 6 Little `2×2 mm` cores, bottom-left origin in mm (`flp metres × 1000`), and non-overlapping rectangles within die bounds.
- **Thermal Stack & Ambient**: All 23 `.lcf` files match Stage B's exact 2-layer Silicon + TIM material stack (`Layer 0: Silicon 1.75e6, 0.01, 0.00015`; `Layer 1: TIM 4e6, 0.25, 2.0e-05`) and `45.0 °C` (`318.15 K`) ambient temperature.
- **Ground-Truth Workloads**: Each of the 23 floorplans already includes 20 held-out HotSpot grid-mode validation simulations (`validation_samples/ptrace/val_sample_001..020.ptrace` and `validation_samples/steady/val_sample_001..020.steady`), generated using the exact same `hotspot -c hotspot.config -model_type grid` solver configuration as Stage B. All **460/460** validation power vectors lie strictly within Stage B's supported ranges (`Big: 10–20 W`, `Little: 5–10 W`).
- **Note on Reference `fp_XXX_steady.ptrace` Files**: The 23 single reference `fp_XXX_steady.ptrace` files were excluded from this benchmark because 4 of them (`Style_2/fp_001`, `Style_2/fp_002`, `Style_2/fp_003`, `Style_2/fp_005`) apply `20 W` to `Core_0_L0`/`Core_1_L0` which are `2×2 mm` Little cores in `Style_2` (outside Stage B's `5–10 W` Little-core bound). Using the 460 held-out `validation_samples` provides 20 valid, strictly comparable HotSpot ground-truth workloads per floorplan across all 23 floorplans.

## 2. Overall Stage A vs Stage B Comparison

| Metric | Stage A (Calibrated 8×8 Matrix) | Stage B (Frozen Lasso, `alpha=0.001`) |
| :--- | :---: | :---: |
| **Distribution Regime** | In-distribution floorplans (held-out power workloads) | Out-of-distribution unseen floorplan geometries (in-range powers) |
| **MAE (°C)** | `0.002598` | `1.491469` |
| **RMSE (°C)** | `0.003032` | `1.917708` |
| **Max Absolute Error (°C)** | `0.007784` | `6.535131` |
| **Hottest-Core Identification Accuracy** | `100.00%` (`460/460`) | `48.26%` (`222/460`) |
| **Feature Engineering Latency — Median / p95 (ms)** | `0.000000` / `0.000000` | `0.697082` / `1.383584` |
| **Model Inference Latency — Median / p95 (ms)** | `0.001450` / `0.002157` | `0.118674` / `0.241208` |
| **Pipeline Total (Features + Inference) — Median / p95 (ms)** | `0.001450` / `0.002157` | `0.821473` / `1.805181` |
| **Backend API Roundtrip — Median / p95 (ms)** | `0.901732` / `2.700946` | `1.319775` / `2.643554` |
| **Model Size (Storage)** | `512 B` raw (`771 B` CSV) per floorplan; `11,776 B` raw (`17,733 B` CSV) for all 23 | `11,197 B` serialized `.joblib` bundle (single model for any valid 8-core layout) |

### Latency Measurement Boundaries
- **Stage A Model Inference**: `live_prediction_time_us / 1000` from `/api/predict` (`R_mat @ P_vec` only, excluding HTTP/JSON parsing).
- **Stage B Feature Engineering**: `feature_engineering_ms` from `/api/stage-b/predict` (`stage_b.ml.features.build_features`, 252 engineered geometry/power features).
- **Stage B Model Inference**: `latency_ms` from `/api/stage-b/predict` (input `X` scaling + Lasso prediction + inverse `Y` scaling, excluding feature engineering and HTTP/JSON).
- **Backend API Roundtrip**: Wall-clock `perf_counter_ns` around Flask `test_client().post(...)`, capturing JSON parsing, validation, feature engineering, inference, and JSON serialization.

## 3. Distribution Analysis (In-Distribution vs Out-of-Distribution)

- **Stage B Training Die Bounding Box (77 Stage B layouts)**: width `6.717–19.869 mm`, height `6.207–20.025 mm`, area `80.52–350.44 mm²`.
- **Original 23 Stage A Floorplans**: All 23 are **unseen layouts** for Stage B (`0` overlap with Stage B training/validation/test layouts). Specifically, `17/23` fall inside Stage B's die width×height bounding box (mean Stage B MAE: `1.2524 °C`), while `6/23` have extreme aspect ratios or smaller/larger die dimensions outside Stage B's die bounding box (mean Stage B MAE: `2.1689 °C`).
- **Stage A**: In-distribution for all 23 floorplan geometries (each floorplan has a dedicated 8×8 thermal resistance matrix calibrated specifically for that layout via HotSpot), evaluated on 20 held-out power workloads per floorplan. Because steady-state linear heat conduction is strictly affine in power ($T = T_{\text{amb}} + R P$) for a fixed floorplan, Stage A achieves near-zero error (`~0.00001 °C`).

## 4. Per-Floorplan Summary

| Floorplan | Die (mm) | In Stage B Die Box? | Stage A MAE (°C) | Stage B MAE (°C) | Stage B RMSE (°C) | Stage B Max Err (°C) | Stage A Hot-Core Acc | Stage B Hot-Core Acc |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Style_1/fp_001` | `9.000×10.000` | `True` | `0.002655` | `1.495469` | `2.088577` | `5.029334` | `100.00%` | `30.00%` |
| `Style_1/fp_002` | `9.000×11.000` | `True` | `0.002478` | `1.271685` | `1.610577` | `3.823197` | `100.00%` | `50.00%` |
| `Style_1/fp_003` | `16.000×8.000` | `True` | `0.002640` | `1.773722` | `2.003654` | `4.384530` | `100.00%` | `35.00%` |
| `Style_2/fp_001` | `10.000×8.000` | `True` | `0.002569` | `1.755068` | `2.088474` | `4.707185` | `100.00%` | `25.00%` |
| `Style_2/fp_002` | `9.000×10.000` | `True` | `0.002690` | `1.597211` | `2.027773` | `4.453818` | `100.00%` | `60.00%` |
| `Style_2/fp_003` | `12.000×6.000` | `False` | `0.002665` | `3.003803` | `3.436057` | `6.535131` | `100.00%` | `25.00%` |
| `Style_2/fp_004` | `10.000×6.000` | `False` | `0.002701` | `1.432627` | `1.753540` | `4.190602` | `100.00%` | `55.00%` |
| `Style_2/fp_005` | `10.000×6.000` | `False` | `0.002496` | `1.801827` | `2.323137` | `4.794257` | `100.00%` | `25.00%` |
| `Style_3/fp_001` | `7.000×14.000` | `True` | `0.002682` | `1.515821` | `1.817431` | `3.907014` | `100.00%` | `40.00%` |
| `Style_3/fp_002` | `13.000×12.000` | `True` | `0.002751` | `1.667726` | `1.888876` | `3.809343` | `100.00%` | `30.00%` |
| `Style_3/fp_003` | `14.000×6.000` | `False` | `0.002611` | `1.836907` | `2.086447` | `4.096719` | `100.00%` | `65.00%` |
| `Style_3/fp_004` | `6.000×14.000` | `False` | `0.002573` | `2.691439` | `3.084970` | `5.993174` | `100.00%` | `35.00%` |
| `Style_3/fp_005` | `14.000×6.000` | `False` | `0.002585` | `2.247002` | `2.641215` | `5.989386` | `100.00%` | `45.00%` |
| `Style_4/fp_001` | `14.000×14.000` | `True` | `0.002838` | `0.786987` | `1.053780` | `2.582484` | `100.00%` | `60.00%` |
| `Style_4/fp_002` | `14.000×14.000` | `True` | `0.002616` | `1.328776` | `1.799800` | `3.950315` | `100.00%` | `55.00%` |
| `Style_4/fp_003` | `14.000×14.000` | `True` | `0.002682` | `0.988923` | `1.210664` | `2.579523` | `100.00%` | `75.00%` |
| `Style_4/fp_004` | `14.000×14.000` | `True` | `0.002440` | `1.511106` | `1.641941` | `2.801278` | `100.00%` | `50.00%` |
| `Style_4/fp_005` | `14.000×14.000` | `True` | `0.002539` | `1.195169` | `1.446080` | `3.055130` | `100.00%` | `45.00%` |
| `Style_4/fp_006` | `14.000×14.000` | `True` | `0.002530` | `0.852371` | `1.188132` | `3.034373` | `100.00%` | `70.00%` |
| `Style_4/fp_007` | `14.000×14.000` | `True` | `0.002430` | `0.905977` | `1.284256` | `3.860849` | `100.00%` | `65.00%` |
| `Style_4/fp_008` | `14.000×14.000` | `True` | `0.002412` | `1.026466` | `1.318597` | `2.721760` | `100.00%` | `55.00%` |
| `Style_4/fp_009` | `14.000×14.000` | `True` | `0.002569` | `0.632494` | `0.787234` | `1.832777` | `100.00%` | `65.00%` |
| `Style_4/fp_010` | `14.000×14.000` | `True` | `0.002599` | `0.985218` | `1.059722` | `1.810659` | `100.00%` | `50.00%` |

## 5. Per-Core Summary

| Core | Samples | Stage A MAE (°C) | Stage A RMSE (°C) | Stage B MAE (°C) | Stage B RMSE (°C) | Stage B Max Err (°C) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `Core_0_L0` | `460` | `0.002663` | `0.003121` | `1.303746` | `1.604981` | `4.757648` |
| `Core_1_L0` | `460` | `0.002661` | `0.003116` | `1.379960` | `1.881885` | `5.277877` |
| `Core_2_L0` | `460` | `0.002674` | `0.003106` | `1.565978` | `1.945333` | `4.745152` |
| `Core_3_L0` | `460` | `0.002644` | `0.003072` | `1.496632` | `1.795699` | `4.802031` |
| `Core_4_L0` | `460` | `0.002446` | `0.002884` | `1.912295` | `2.507468` | `6.535131` |
| `Core_5_L0` | `460` | `0.002542` | `0.002954` | `1.281465` | `1.660969` | `4.697978` |
| `Core_6_L0` | `460` | `0.002546` | `0.002962` | `1.678453` | `2.179589` | `5.194306` |
| `Core_7_L0` | `460` | `0.002608` | `0.003033` | `1.313224` | `1.580412` | `3.809343` |

## 6. Generated Artifacts & Reproducibility

- `comparison.csv`: Overall Stage A vs Stage B accuracy, latency, hottest-core accuracy, and model size table.
- `per_floorplan.csv`: All 23 floorplans with die dimensions, OOD box indicator, error metrics, and latencies.
- `per_core.csv`: Per-core (`Core_0_L0`–`Core_7_L0`) error breakdown.
- `predictions.csv`: All `3,680` individual core predictions (`460` workloads × `8` cores) with HotSpot ground truth.
- `mae_comparison.svg`, `rmse_comparison.svg`, `latency_comparison.svg`: Comparison charts.

### Reproducibility Command
```bash
source ~/.venvs/temperature-predictor-preview/bin/activate
cd ~/temperature-predictor-preview/temperature_project
PYTHONDONTWRITEBYTECODE=1 python stage_b/benchmarks/stage_a_vs_stage_b_benchmark.py
```
