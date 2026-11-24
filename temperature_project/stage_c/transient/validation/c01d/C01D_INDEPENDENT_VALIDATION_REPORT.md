# Stage C Step 6 — Pilot C-01D Independent Validation Report (`Style_1/fp_001`)

## 1. Executive Summary

This report documents the independent validation of the frozen Stage C **One-Speed** (8-parameter single-RC) and **Two-Speed** (24-parameter dual-RC) discrete-time transient temperature models on a fresh, deterministically seeded 200-step transient power workload (**Pilot C-01D**) for the 2D floorplan `Style_1/fp_001` (`8` active cores, `3` passive `FILL` blocks, $\Delta t = 0.01\text{ s}$, total duration $2.00\text{ s}$, initial uniform temperature $318.15\text{ K} = 45.0\text{ }^\circ\text{C}$).

All six previously calibrated models (`Case 1: C-01A -> C-01B`, `Case 2: C-01B -> C-01A`, and `Case 3: Joint C-01A + C-01B` for both One-Speed and Two-Speed architectures) were evaluated **as strictly frozen models**:
- **Zero retraining, zero optimization, and zero parameter adjustments** were performed.
- All six frozen parameter JSON files and the fixed Stage A $8\times8$ thermal resistance matrix $R$ (`thermal_matrix_fp001.csv`) were verified by SHA-256 hash before and after evaluation.
- Predictions were computed strictly from `c01d_independent.ptrace` before loading the HotSpot 6.0 ($64\times64$ grid mode) reference trace `c01d_independent.ttrace`.

### Key Validation Findings on Pilot C-01D
- **Primary Model Comparison (Case 3 Joint A+B)**:
  - **One-Speed Case 3 (Joint A+B)**: $\text{RMSE} = \mathbf{7.1890\text{ }^\circ\text{C}}$, $\text{MAE} = \mathbf{5.7677\text{ }^\circ\text{C}}$, $\text{MSE} = \mathbf{51.6823\text{ }^\circ\text{C}^2}$, $\text{Max Error} = \mathbf{18.8466\text{ }^\circ\text{C}}$ (on `Core_6_L0` at step 13, $t = 0.13\text{ s}$).
  - **Two-Speed Case 3 (Joint A+B)**: $\text{RMSE} = \mathbf{1.8615\text{ }^\circ\text{C}}$ (**$3.86\times$ reduction** / $-74.11\%$), $\text{MAE} = \mathbf{1.5061\text{ }^\circ\text{C}}$ (**$3.83\times$ reduction** / $-73.89\%$), $\text{MSE} = \mathbf{3.4651\text{ }^\circ\text{C}^2}$ (**$14.92\times$ reduction** / $-93.30\%$), $\text{Max Error} = \mathbf{5.0555\text{ }^\circ\text{C}}$ (**$3.73\times$ reduction** / $-73.18\%$, on `Core_6_L0` at step 121, $t = 1.21\text{ s}$).
- **Best Overall Model on Pilot C-01D (Two-Speed Case 1: A $\to$ B)**:
  - Achieved $\text{RMSE} = \mathbf{1.7485\text{ }^\circ\text{C}}$ (**$4.10\times$ lower** than One-Speed Case 1), $\text{MAE} = \mathbf{1.4265\text{ }^\circ\text{C}}$, $\text{MSE} = \mathbf{3.0574\text{ }^\circ\text{C}^2}$, and $\text{Max Error} = \mathbf{4.3124\text{ }^\circ\text{C}}$ (on `Core_3_L0` at step 3, $t = 0.03\text{ s}$).
- **Cross-Workload Consistency (`C-01C` vs. `C-01D`)**:
  - Across two completely independent unseen asynchronous workloads (`C-01C` and `C-01D`), the frozen Two-Speed models consistently maintain $\text{RMSE} \in [1.66, 2.07]\text{ }^\circ\text{C}$ and $\text{MAE} \in [1.28, 1.65]\text{ }^\circ\text{C}$, whereas the frozen One-Speed models remain limited to $\text{RMSE} \in [6.95, 7.25]\text{ }^\circ\text{C}$ and $\text{MAE} \in [5.64, 5.81]\text{ }^\circ\text{C}$ with maximum errors of $18.69\text{--}20.06\text{ }^\circ\text{C}$.
- **Speed and Storage Efficiency**:
  - HotSpot 6.0 ($64\times64$ grid mode) required **$492.37\text{ s}$** (`492,370,292 µs`) to simulate the 200-step `C-01D` trace.
  - The frozen **Two-Speed Case 3** predictor simulated all 200 steps in **$512.10\text{ }\mu\text{s}$** (`0.512 ms` median, `$2.56 µs/step$`) — a **$961,477\times$ speedup** over HotSpot grid simulation — while requiring only **$192\text{ B}$** of raw `float64` transient storage (`24` parameters), or **$704\text{ B}$** (`88` parameters) when packaged with the fixed Stage A resistance matrix $R$.

---

## 2. Summary of Created Files

All new files were created strictly within the two authorized directories:

### A. Simulation Workspace (`stage_c/transient/simulations/c01d/`)
- `fp_001.lcf` (copied from `c01a`, SHA-256: `ef060f1319544c6bdefb6972dfae881e188d87c1b6518a59646a1750b7ce4c02`)
- `fp_001_layer_0.flp` (copied from `c01a`, SHA-256: `a512a6e929a6e6ebc88a3d3d88edd5e8ba27d7eb6c6b3eb475ceae9a8be5a7ba`)
- `fp_001_tim.flp` (copied from `c01a`, SHA-256: `d54ab498c1648800a84dcffbef2577685744b8d5cfa726c52dd7e63d08b2e972`)
- `hotspot.config` (copied from `c01a`, SHA-256: `366a046502053f3846d7cbc462d8939485ec905bbeb52b929200cd8656edf940`)
- `c01d_independent.ptrace` (200-step seeded power trace, SHA-256: `e1d4f21d707aa8e8791d33f2b988a1740f37a886fae480da7747ba13de9f56b9`)
- `c01d_power_schedule.json` (deterministic schedule metadata for `RANDOM_SEED = 20261119`)
- `c01d_independent.ttrace` (HotSpot 6.0 reference transient temperature output, 200 rows $\times$ 11 columns in Kelvin, SHA-256: `e04d9f6827a5876b4a06ad3ce891e899b9c143f31a4c831b1282bd0c29d439f2`)
- `c01d_time_averaged.steady` (HotSpot time-averaged steady-state grid summary)

### B. Validation & Visualization Workspace (`stage_c/transient/validation/c01d/`)
- `generate_c01d_workload.py` (deterministic seeded power trace generator and validator)
- `evaluate_c01d_independent.py` (strictly target-isolated frozen-model evaluator and SVG plot generator)
- `test_c01d_validation.py` (7-test unit and verification suite)
- `c01d_power_schedule.json` (copy of schedule metadata)
- `c01d_validation_summary.json` (complete machine-readable validation metrics, checksums, and benchmarks)
- `c01d_overall_6models_comparison.csv` (overall accuracy, latency, and storage comparison across all 6 frozen models)
- `c01d_per_core_errors.csv` (per-core metrics across all 8 cores and all 6 frozen models)
- `c01d_time_window_errors.csv` (4-window temporal error breakdown across all 6 frozen models)
- `predictions/one_speed_Case1_A_then_B_on_c01d.csv` and `.ttrace`
- `predictions/one_speed_Case2_B_then_A_on_c01d.csv` and `.ttrace`
- `predictions/one_speed_Case3_Joint_AB_on_c01d.csv` and `.ttrace`
- `predictions/two_speed_Case1_A_then_B_on_c01d.csv` and `.ttrace`
- `predictions/two_speed_Case2_B_then_A_on_c01d.csv` and `.ttrace`
- `predictions/two_speed_Case3_Joint_AB_on_c01d.csv` and `.ttrace`
- `plots/plot1_c01d_8core_hotspot_vs_onespeed_vs_twospeed.svg`
- `plots/plot2_c01d_overall_rmse_and_mae_comparison.svg`
- `plots/plot3_c01d_per_core_rmse_comparison.svg`
- `plots/plot4_c01d_error_versus_time.svg`
- `plots/plot5_c01c_vs_c01d_accuracy_comparison.svg`
- `plots/plot6_prediction_time_vs_model_size.svg`
- `C01D_INDEPENDENT_VALIDATION_REPORT.md` (this report)

---

## 3. Pilot C-01D Workload Design, Random Seed, and Power Ranges

### Deterministic Generation Protocol
- **Random Seed**: `RANDOM_SEED = 20261119` using Python's standard library `random.Random(20261119)`.
- **Pre-Simulation Freezing**: The workload was generated once and frozen prior to running HotSpot or any model evaluation. No model predictions or error metrics were used to select, filter, or tune the workload.
- **Physical Realism & Rich Dynamics**:
  - Each core cycles independently through three physical operating regimes with staggered starting parity (even-indexed vs. odd-indexed cores rotated by `c_idx // 2`), ensuring asynchronous per-core transitions and opposing core power changes:
    1. `HIGH_BURST`: short high-power bursts lasting $8\text{--}16$ steps ($0.08\text{--}0.16\text{ s}$), drawn from $[17.5, 20.0]\text{ W}$ for Big cores and $[8.8, 10.0]\text{ W}$ for Little cores.
    2. `LOW_DROP`: sudden power reductions lasting $12\text{--}24$ steps ($0.12\text{--}0.24\text{ s}$), drawn from $[10.0, 11.8]\text{ W}$ for Big cores and $[5.0, 5.9]\text{ W}$ for Little cores.
    3. `MID_HOLD`: stable intermediate plateaus lasting $28\text{--}42$ steps ($0.28\text{--}0.42\text{ s}$), drawn from $[13.0, 16.0]\text{ W}$ for Big cores and $[6.6, 8.0]\text{ W}$ for Little cores.
- **Summary Statistics of `c01d_independent.ptrace`**:
  - **Dimensions**: `200` time steps $\times$ `11` blocks (`dt = 0.01 s`, total duration `2.00 s`).
  - **Distinct 8-Core Power Vectors**: `67` unique power states across `66` chip-level transition steps.
  - **Opposing Core Transitions**: `8` exact single-step opposing transitions (steps `81, 82, 93, 95, 127, 162, 170, 183` where one or more cores jump up while other cores drop down at the exact same instant) and `158` ten-step ($0.10\text{ s}$) windows containing opposing core power changes.
  - **Total Chip Power**: $\min = 59.78\text{ W}$, $\max = 82.75\text{ W}$, $\text{mean} = 71.95\text{ W}$, $\text{std} = 4.86\text{ W}$ (starting at $73.41\text{ W}$ at step 1 and ending at $74.43\text{ W}$ at step 200).
  - **RMS Power Difference vs. Prior Workloads**:
    - vs. `C-01A` (constant): $3.6166\text{ W}$ per core
    - vs. `C-01B` (synchronous 4-phase): $3.6493\text{ W}$ per core
    - vs. `C-01C` (unseen test): $2.9222\text{ W}$ per core

### Per-Core Power Range and Segment Summary (`C-01D`)

| Block Name | Block Role | Allowed Bounds (W) | Actual Min (W) | Actual Max (W) | Mean Power (W) | Number of Segments | Complete Step-by-Step Schedule (`rows: power`) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| `Core_0_L0` | Big Core | `[10.0, 20.0]` | `10.39` | `19.29` | `14.26` | `10` | `1..24: 10.87W`, `25..40: 19.29W`, `41..61: 10.39W`, `62..102: 13.06W`, `103..117: 18.40W`, `118..129: 10.49W`, `130..137: 19.20W`, `138..167: 15.17W`, `168..179: 11.09W`, `180..200: 18.33W` |
| `Core_1_L0` | Big Core | `[10.0, 20.0]` | `10.01` | `18.88` | `14.29` | `10` | `1..16: 18.88W`, `17..28: 10.01W`, `29..39: 18.70W`, `40..81: 15.89W`, `82..98: 10.70W`, `99..106: 17.85W`, `107..126: 10.57W`, `127..157: 14.72W`, `158..169: 17.72W`, `170..200: 11.52W` |
| `Core_2_L0` | Little Core | `[5.0, 10.0]` | `5.08` | `9.43` | `7.43` | `12` | `1..11: 9.43W`, `12..23: 5.65W`, `24..60: 7.66W`, `61..71: 9.22W`, `72..83: 5.08W`, `84..92: 9.36W`, `93..126: 7.49W`, `127..138: 5.44W`, `139..150: 8.89W`, `151..165: 5.54W`, `166..179: 5.61W`, `180..200: 9.36W` |
| `Core_3_L0` | Little Core | `[5.0, 10.0]` | `5.14` | `9.86` | `7.01` | `10` | `1..18: 5.20W`, `19..33: 8.99W`, `34..68: 6.62W`, `69..81: 5.66W`, `82..91: 9.63W`, `92..110: 5.14W`, `111..147: 6.68W`, `148..161: 9.86W`, `162..181: 5.79W`, `182..200: 9.12W` |
| `Core_4_L0` | Little Core | `[5.0, 10.0]` | `5.29` | `9.55` | `7.09` | `9` | `1..19: 5.69W`, `20..58: 7.84W`, `59..73: 9.17W`, `74..94: 5.29W`, `95..108: 9.55W`, `109..144: 6.92W`, `145..159: 5.78W`, `160..172: 9.49W`, `173..200: 5.84W` |
| `Core_5_L0` | Little Core | `[5.0, 10.0]` | `5.26` | `9.93` | `7.46` | `11` | `1..13: 8.87W`, `14..54: 7.30W`, `55..70: 5.26W`, `71..78: 9.62W`, `79..92: 5.50W`, `93..134: 7.96W`, `135..143: 9.76W`, `144..161: 5.46W`, `162..171: 9.93W`, `172..187: 9.37W`, `188..200: 5.34W` |
| `Core_6_L0` | Little Core | `[5.0, 10.0]` | `5.09` | `9.82` | `7.09` | `11` | `1..12: 5.21W`, `13..21: 9.35W`, `22..42: 5.44W`, `43..80: 6.84W`, `81..94: 9.43W`, `95..111: 5.11W`, `112..126: 9.82W`, `127..155: 7.90W`, `156..169: 5.09W`, `170..182: 9.82W`, `183..200: 5.77W` |
| `Core_7_L0` | Little Core | `[5.0, 10.0]` | `5.20` | `9.90` | `7.32` | `12` | `1..15: 9.26W`, `16..35: 5.71W`, `36..43: 9.90W`, `44..80: 7.47W`, `81..95: 5.59W`, `96..103: 9.84W`, `104..125: 5.20W`, `126..153: 7.75W`, `154..161: 9.16W`, `162..182: 5.67W`, `183..190: 9.57W`, `191..200: 9.15W` |
| `FILL_0..2_L0` | Passive Silicon | `0.0` | `0.00` | `0.00` | `0.00` | `1` | `1..200: 0.00W` |

---

## 4. HotSpot Reference Simulation (`C-01D`)

- **Working Directory**: `/home/pardhu/temperature_project/stage_c/transient/simulations/c01d`
- **Exact Command Executed**:
  ```bash
  /home/pardhu/HotSpot/hotspot \
    -c hotspot.config \
    -f fp_001_layer_0.flp \
    -p c01d_independent.ptrace \
    -grid_layer_file fp_001.lcf \
    -model_type grid \
    -init_temp 318.15 \
    -sampling_intvl 0.01 \
    -o c01d_independent.ttrace \
    -steady_file c01d_time_averaged.steady
  ```
- **Exit Code**: `0`
- **Wall-Clock Runtime**: **`492.3703 seconds`** (`8.21 minutes`)
- **Output Dimensions**: `200` data rows $\times$ `11` block columns (`8` active cores + `3` passive `FILL` blocks) in Kelvin, converted to Celsius via $T_{^\circ\text{C}} = T_{\text{K}} - 273.15$.
- **Overall Active-Core Temperature Range (`C-01D`)**:
  - **Minimum**: **$50.56\text{ }^\circ\text{C}$** ($323.71\text{ K}$) on `Core_0_L0` at step 1 ($t = 0.01\text{ s}$)
  - **Maximum**: **$70.71\text{ }^\circ\text{C}$** ($343.86\text{ K}$) on `Core_6_L0` at step 182 ($t = 1.82\text{ s}$)

### Per-Core HotSpot Reference Temperature Summary (`C-01D`)

| Core | Step 1 ($t=0.01\text{ s}$) | Min Temp ($^\circ\text{C}$) [Step] | Max Temp ($^\circ\text{C}$) [Step] | Final Step 200 ($t=2.00\text{ s}$) | Time-Averaged Steady ($^\circ\text{C}$) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `Core_0_L0` | `50.56` | `50.56` [step 1] | `59.41` [step 200] | `59.41` | `131.01` |
| `Core_1_L0` | `54.27` | `52.23` [step 19] | `59.02` [step 167] | `56.37` | `131.04` |
| `Core_2_L0` | `60.27` | `57.79` [step 14] | `67.18` [step 187] | `66.34` | `137.56` |
| `Core_3_L0` | `56.08` | `56.08` [step 1] | `68.39` [step 150] | `67.70` | `138.75` |
| `Core_4_L0` | `55.62` | `55.62` [step 1] | `67.07` [step 161] | `62.76` | `137.17` |
| `Core_5_L0` | `61.35` | `59.82` [step 56] | `68.85` [step 182] | `62.34` | `138.83` |
| `Core_6_L0` | `57.83` | `57.83` [step 1] | `70.71` [step 182] | `65.03` | `140.16` |
| `Core_7_L0` | `61.09` | `59.19` [step 16] | `67.70` [step 190] | `67.19` | `138.54` |

---

## 5. Frozen-Model Overall Accuracy Table (All 6 Models on `C-01D`)

| Architecture | Frozen Model Case | Parameter File SHA-256 (Verified Unchanged) | C-01D MSE ($^\circ\text{C}^2$) | C-01D RMSE ($^\circ\text{C}$) | C-01D MAE ($^\circ\text{C}$) | C-01D Max Error ($^\circ\text{C}$) | Worst-Case Location (Core, Step, Time) |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **One-Speed** (`8` params) | `Case 1 (A -> B)` | `6c61427e7fc1e27d...` | `51.381397` | `7.168082` | `5.787352` | `18.694983` | `Core_6_L0`, step `13` (`0.13 s`) |
| **One-Speed** (`8` params) | `Case 2 (B -> A)` | `bc9cbab12ff06a5a...` | `52.577745` | `7.251051` | `5.807631` | `18.941888` | `Core_6_L0`, step `13` (`0.13 s`) |
| **One-Speed** (`8` params) | **`Case 3 (Joint A+B)`** | `c50a7c7cf13971b6...` | **`51.682325`** | **`7.189042`** | **`5.767739`** | **`18.846582`** | `Core_6_L0`, step `13` (`0.13 s`) |
| **Two-Speed** (`24` params) | `Case 1 (A -> B)` | `90a18ecbcdb5cd35...` | **`3.057366`** | **`1.748532`** | **`1.426533`** | **`4.312399`** | `Core_3_L0`, step `3` (`0.03 s`) |
| **Two-Speed** (`24` params) | `Case 2 (B -> A)` | `78ae532f1e1a0500...` | `4.270816` | `2.066595` | `1.652685` | `5.583101` | `Core_6_L0`, step `121` (`1.21 s`) |
| **Two-Speed** (`24` params) | **`Case 3 (Joint A+B)`** | `ddfb90a7c8738275...` | **`3.465066`** | **`1.861469`** | **`1.506068`** | **`5.055516`** | `Core_6_L0`, step `121` (`1.21 s`) |

---

## 6. Per-Core Error Table on Pilot C-01D

### A. Primary Comparison: One-Speed Case 3 (Joint A+B) vs. Two-Speed Case 3 (Joint A+B)

| Core Name | Core Type | One-Speed Case 3 RMSE ($^\circ\text{C}$) | Two-Speed Case 3 RMSE ($^\circ\text{C}$) | RMSE Reduction Factor | One-Speed Case 3 MAE ($^\circ\text{C}$) | Two-Speed Case 3 MAE ($^\circ\text{C}$) | One-Speed Case 3 MaxErr ($^\circ\text{C}$) [Step] | Two-Speed Case 3 MaxErr ($^\circ\text{C}$) [Step] |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Core_0_L0` | Big | `4.2132` | **`1.2458`** | **$3.38\times$** | `3.6024` | **`1.0261`** | `9.3430` [step 29] | **`3.2659`** [step 5] |
| `Core_1_L0` | Big | `5.1386` | **`1.2821`** | **$4.01\times$** | `4.2107` | **`1.0587`** | `9.8360` [step 11] | **`2.8441`** [step 185] |
| `Core_2_L0` | Little | `7.5294` | **`1.7550`** | **$4.29\times$** | `6.2633` | **`1.5104`** | `15.8460` [step 8] | **`4.0729`** [step 84] |
| `Core_3_L0` | Little | `7.5626` | **`1.9130`** | **$3.95\times$** | `6.0180` | **`1.5137`** | `16.3513` [step 20] | **`4.7086`** [step 82] |
| `Core_4_L0` | Little | `7.4667` | **`1.7008`** | **$4.39\times$** | `6.1480` | **`1.3802`** | `13.3419` [step 20] | **`4.0995`** [step 96] |
| `Core_5_L0` | Little | `8.0816` | **`2.2110`** | **$3.66\times$** | `6.6495` | **`1.9031`** | `16.7349` [step 6] | **`4.5202`** [step 175] |
| `Core_6_L0` | Little | `8.3928` | **`2.6254`** | **$3.20\times$** | `6.9969` | **`2.1999`** | `18.8466` [step 13] | **`5.0555`** [step 121] |
| `Core_7_L0` | Little | `7.9946` | **`1.7640`** | **$4.53\times$** | `6.2532` | **`1.4564`** | `16.9638` [step 13] | **`4.8435`** [step 96] |

### B. All Three Two-Speed Calibration Cases (Per-Core RMSE / MAE / Max Error on `C-01D`)

| Core Name | Two-Speed Case 1 (`A -> B`) RMSE / MAE / Max ($^\circ\text{C}$) | Two-Speed Case 2 (`B -> A`) RMSE / MAE / Max ($^\circ\text{C}$) | Two-Speed Case 3 (`Joint A+B`) RMSE / MAE / Max ($^\circ\text{C}$) |
| :--- | :---: | :---: | :---: |
| `Core_0_L0` | `1.1570` / `0.9500` / `2.6923` | `1.4502` / `1.1867` / `3.7700` | `1.2458` / `1.0261` / `3.2659` |
| `Core_1_L0` | `1.1351` / `1.0156` / `3.4620` | `1.4928` / `1.1478` / `3.2554` | `1.2821` / `1.0587` / `2.8441` |
| `Core_2_L0` | `1.5614` / `1.3693` / `3.4518` | `2.0082` / `1.7043` / `4.5238` | `1.7550` / `1.5104` / `4.0729` |
| `Core_3_L0` | `1.8601` / `1.4543` / `4.3124` | `2.0762` / `1.6464` / `5.1578` | `1.9130` / `1.5137` / `4.7086` |
| `Core_4_L0` | `1.6742` / `1.4858` / `3.4868` | `1.8546` / `1.4072` / `4.5453` | `1.7008` / `1.3802` / `4.0995` |
| `Core_5_L0` | `2.0037` / `1.7163` / `4.0092` | `2.4748` / `2.0953` / `5.0240` | `2.2110` / `1.9031` / `4.5202` |
| `Core_6_L0` | `2.5564` / `2.1287` / `4.2477` | `2.7965` / `2.3090` / `5.5831` | `2.6254` / `2.1999` / `5.0555` |
| `Core_7_L0` | `1.6065` / `1.2923` / `4.1249` | `2.0267` / `1.7248` / `5.3534` | `1.7640` / `1.4564` / `4.8435` |

---

## 7. Time-Window Error Table on Pilot C-01D

Using the exact same four non-overlapping inclusive step intervals defined for `C-01C`:
1. **`0.00–0.10 s`**: Steps `1..10` inclusive ($t = 0.01\text{--}0.10\text{ s}$, `10` steps $\times$ `8` cores = `80` points)
2. **`0.10–0.50 s`**: Steps `11..50` inclusive ($t = 0.11\text{--}0.50\text{ s}$, `40` steps $\times$ `8` cores = `320` points)
3. **`0.50–1.00 s`**: Steps `51..100` inclusive ($t = 0.51\text{--}1.00\text{ s}$, `50` steps $\times$ `8` cores = `400` points)
4. **`1.00–2.00 s`**: Steps `101..200` inclusive ($t = 1.01\text{--}2.00\text{ s}$, `100` steps $\times$ `8` cores = `800` points)

| Time Window | Step Range | One-Speed Case 3 RMSE / MAE / Max ($^\circ\text{C}$) | Two-Speed Case 1 (`A->B`) RMSE / MAE / Max ($^\circ\text{C}$) | Two-Speed Case 2 (`B->A`) RMSE / MAE / Max ($^\circ\text{C}$) | Two-Speed Case 3 (`Joint`) RMSE / MAE / Max ($^\circ\text{C}$) | Case 3 Joint RMSE Improvement |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`0.00–0.10 s`** | `1..10` | `12.9743` / `12.4998` / `16.7349` | `2.3435` / `1.9517` / `4.3124` | `2.2724` / `2.0324` / `4.4462` | **`2.2493`** / **`1.9457`** / **`3.8387`** | **$5.77\times$ lower RMSE** |
| **`0.10–0.50 s`** | `11..50` | `11.2342` / `10.8211` / `18.8466` | **`1.6974`** / **`1.4036`** / **`4.1971`** | `1.8847` / `1.5321` / `5.2411` | `1.7340` / `1.4382` / `4.7578` | **$6.48\times$ lower RMSE** |
| **`0.50–1.00 s`** | `51..100` | `6.4510` / `5.7391` / `11.0891` | **`1.6353`** / **`1.2855`** / **`4.1249`** | `2.1820` / `1.6574` / `5.3534` | `1.9012` / `1.4361` / `4.8435` | **$3.39\times$ lower RMSE** |
| **`1.00–2.00 s`** | `101..200` | `3.9039` / `3.0875` / `9.8931` | **`1.7539`** / **`1.4537`** / **`4.2477`** | `2.0552` / `1.6606` / `5.5831` | `1.8478` / `1.5242` / `5.0555` | **$2.11\times$ lower RMSE** |

### Physical Interpretation Across Time Windows
1. **Early Startup (`0.00–0.10 s`) and Rapid Switching (`0.10–0.50 s`)**:
   - The One-Speed model suffers severe thermal lag ($\text{RMSE} = 12.97\text{ }^\circ\text{C}$ in `0.00–0.10 s` and $11.23\text{ }^\circ\text{C}$ in `0.10–0.50 s`) because its single time constant ($\tau \approx 5.2\text{--}9.1\text{ s}$) cannot track sub-10 ms die self-heating.
   - The Two-Speed model's fast state $F_i[k]$ ($\tau_{\text{fast}} \approx 5.2\text{--}11.6\text{ ms}$) immediately captures the rapid silicon step response, slashing RMSE to $2.25\text{ }^\circ\text{C}$ in `0.00–0.10 s` (**$5.77\times$ reduction**) and $1.73\text{ }^\circ\text{C}$ in `0.10–0.50 s` (**$6.48\times$ reduction**).
2. **Sustained Multi-Transition Regimes (`0.50–1.00 s` and `1.00–2.00 s`)**:
   - As the One-Speed state continues accumulating steady-state target drift during repeated bursts, by $t = 2.00\text{ s}$ it overshoots the actual HotSpot temperature by $+3.80\text{ to } +9.89\text{ }^\circ\text{C}$ across all 8 cores.
   - The Two-Speed model's slow state $S_i[k]$ ($\tau_{\text{slow}} \approx 40.9\text{--}51.3\text{ s}$) prevents steady-state drift while $F_i[k]$ tracks every high-frequency power burst and drop, keeping RMSE below $1.91\text{ }^\circ\text{C}$ across the entire $0.50\text{--}2.00\text{ s}$ span.

---

## 8. Unseen Generalization Comparison: `C-01C` vs. `C-01D`

| Frozen Model | C-01C RMSE ($^\circ\text{C}$) | C-01D RMSE ($^\circ\text{C}$) | C-01C MAE ($^\circ\text{C}$) | C-01D MAE ($^\circ\text{C}$) | C-01C Max Error ($^\circ\text{C}$) | C-01D Max Error ($^\circ\text{C}$) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **One-Speed Case 1 (`A -> B`)** | `6.9583` | `7.1681` | `5.6561` | `5.7874` | `19.9261` | `18.6950` |
| **One-Speed Case 2 (`B -> A`)** | `6.9920` | `7.2511` | `5.6800` | `5.8076` | `20.0564` | `18.9419` |
| **One-Speed Case 3 (`Joint A+B`)** | **`6.9498`** | **`7.1890`** | **`5.6400`** | **`5.7677`** | **`20.0001`** | **`18.8466`** |
| **Two-Speed Case 1 (`A -> B`)** | `1.6610` | **`1.7485`** | `1.3113` | **`1.4265`** | **`4.2980`** | **`4.3124`** |
| **Two-Speed Case 2 (`B -> A`)** | `1.8056` | `2.0666` | `1.3780` | `1.6527` | `5.3357` | `5.5831` |
| **Two-Speed Case 3 (`Joint A+B`)** | **`1.6558`** | `1.8615` | **`1.2829`** | `1.5061` | `4.8773` | `5.0555` |

### Why `C-01D` Is Slightly More Challenging Than `C-01C`
- `C-01D` contains **67 distinct 8-core power vectors** and **66 transition steps** (compared with 17 distinct vectors and 16 transition steps in `C-01C`), with repeated short bursts ($8\text{--}16$ steps) and `8` instantaneous opposing core transitions.
- Even under $4\times$ higher switching frequency, the frozen Two-Speed models generalize with virtually identical error bounds ($\Delta\text{RMSE} = +0.09\text{ }^\circ\text{C}$ for Case 1 and $+0.21\text{ }^\circ\text{C}$ for Case 3), confirming that the 24-parameter dual-RC model captures the underlying physical time scales rather than overfitting to a specific switching schedule.

---

## 9. Prediction Time and Model Storage Comparison

| Metric | HotSpot 6.0 Grid (`C-01D`) | Frozen One-Speed (Case 3) | Frozen Two-Speed (Case 3) | Two-Speed vs. One-Speed | Two-Speed vs. HotSpot |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **200-Step Trajectory Runtime** | `492.3703 s` (`492,370,292 µs`) | `203.37 µs` (`0.203 ms` median) | **`512.10 µs`** (`0.512 ms` median) | `2.52x` (`+308.7 µs`) | **`961,477x faster`** |
| **Single-Step Latency (`dt = 0.01 s`)** | `2.4619 s/step` | `1.0168 µs/step` | **`2.5605 µs/step`** | `2.52x` | **`961,477x faster`** |
| **Transient Parameter Count** | Full $64\times64$ multi-layer RC mesh | `8` (`float64`) | **`24` (`float64`)** | `3.0x` (`+16` params) | — |
| **Transient Raw `float64` Storage** | — | `64 B` (`316 B` CSV) | **`192 B`** (`679 B` CSV) | `3.0x` (`+128 B`) | — |
| **Fixed Stage A $R$ Matrix Storage** | — | `512 B` (`64` params, `771 B` CSV) | **`512 B`** (`64` params, `771 B` CSV) | `1.0x` (identical $R$) | — |
| **Total Packaged Runtime Storage** | — | `576 B` (`72` params) | **`704 B`** (`88` params) | **`1.22x` (`+128 B`)** | — |

---

## 10. Generated SVG Visualizations (`stage_c/transient/validation/c01d/plots/`)

1. **Plot 1 — 8-Core Temperature Curves (`HotSpot` vs. `One-Speed` vs. `Two-Speed`)**:
   - Path: `stage_c/transient/validation/c01d/plots/plot1_c01d_8core_hotspot_vs_onespeed_vs_twospeed.svg`
2. **Plot 2 — Overall RMSE and MAE Comparison Across All 6 Frozen Models**:
   - Path: `stage_c/transient/validation/c01d/plots/plot2_c01d_overall_rmse_and_mae_comparison.svg`
3. **Plot 3 — Per-Core RMSE Comparison Across All 8 Cores**:
   - Path: `stage_c/transient/validation/c01d/plots/plot3_c01d_per_core_rmse_comparison.svg`
4. **Plot 4 — Instantaneous 8-Core Prediction Error vs. Time ($t = 0.01\text{--}2.00\text{ s}$)**:
   - Path: `stage_c/transient/validation/c01d/plots/plot4_c01d_error_versus_time.svg`
5. **Plot 5 — Unseen Generalization Consistency (`C-01C` vs. `C-01D` RMSE & MAE)**:
   - Path: `stage_c/transient/validation/c01d/plots/plot5_c01c_vs_c01d_accuracy_comparison.svg`
6. **Plot 6 — Prediction Latency vs. Raw `float64` Model Size**:
   - Path: `stage_c/transient/validation/c01d/plots/plot6_prediction_time_vs_model_size.svg`

---

## 11. Scientific Scope Statement: What Is Proven vs. What Remains

### What Pilot C-01D Independently Proves
1. **Multi-Workload Unseen Temporal Generalization on `Style_1/fp_001`**:
   - Across two independently generated unseen transient workloads (`C-01C` with 17 power states and `C-01D` with 67 seeded power states, short bursts, sudden cooling drops, and opposing transitions), the frozen 24-parameter Two-Speed predictor consistently achieves $\text{RMSE} < 1.87\text{ }^\circ\text{C}$ (Case 3 Joint) and $< 1.75\text{ }^\circ\text{C}$ (Case 1), reducing RMSE by **$3.86\times\text{--}4.20\times$** and Max Error by **$3.73\times\text{--}4.33\times$** compared with the 8-parameter One-Speed baseline.
2. **Negligible Computational Overhead**:
   - Adding a second RC branch per core adds only `128 bytes` of raw `float64` parameters (`704 B` total with Stage A $R$) and executes 200 time steps in $\sim 0.51\text{ ms}$ (**nearly $10^6\times$ faster** than HotSpot 6.0 grid mode).

### Honest Limitations and Remaining Research Scope
1. **Single-Floorplan Validation (`Style_1/fp_001` Only)**:
   - All four Stage C experiments (`C-01A`, `C-01B`, `C-01C`, `C-01D`) use the same 2D floorplan (`Style_1/fp_001`) and its pre-extracted Stage A $8\times8$ thermal resistance matrix $R$. These results do **not** yet prove zero-shot generalization of the transient parameters ($\beta_i, \tau_{\text{fast},i}, \tau_{\text{slow},i}$) to unseen floorplan geometries (`fp_002..fp_100`), different core areas/aspect ratios, or unseen spatial layouts without per-floorplan calibration or geometry-conditioned parameter prediction (Stage B integration).
2. **2.00-Second Horizon vs. Multi-Minute Package Transients**:
   - Because all four traces span $2.00\text{ s}$ ($200 \times 0.01\text{ s}$), the slow time constant $\tau_{\text{slow},i} \approx 34\text{--}51\text{ s}$ is identified from its initial linear heating slope over $0\text{--}2\text{ s}$. Longer simulations ($10\text{--}300\text{ s}$) are needed to validate full package/heatsink saturation accuracy.
3. **Diagonal Transient Filtering vs. Off-Diagonal Cross-Coupling Lag**:
   - In the current Two-Speed formulation, the instant steady-state driving term $D_i[k] = (R P[k])_i$ filters self-heating ($R_{ii} P_i[k]$) and lateral cross-heating ($R_{ij} P_j[k], j \neq i$) through the same per-core fast/slow states. Instantaneous lateral power jumps on adjacent cores can produce $\sim 3\text{--}5\text{ }^\circ\text{C}$ transient errors because true lateral heat diffusion has a finite propagation delay not separated from self-heating.
