# Stage C — Step 4: Unseen Transient Evaluation Report (`Pilot C-01C`)

## 1. Overview & Experimental Setup

To evaluate true unseen generalization of the Stage C one-speed transient temperature predictor on `Style_1/fp_001` without recalibration, we designed an asynchronous, per-core varying 200-step transient experiment (**Pilot `C-01C`**, $2.00\text{ s}$ at $\Delta t = 0.01\text{ s}$, starting from $T(0) = 45.0^\circ\text{C} = 318.15\text{ K}$), simulated ground truth with HotSpot 6.0 ($64\times64$ grid mode), and evaluated all three frozen Step 3 models:
1. **Case 1 (`A -> B`)**: `parameters/case1_final_A_then_B.json`
2. **Case 2 (`B -> A`)**: `parameters/case2_final_B_then_A.json`
3. **Case 3 (`Joint A + B`)**: `parameters/case3_final_joint_AB.json`

* **Plot Artifact**: [c01c_8core_temperature_comparison.svg](c01c_8core_temperature_comparison.svg) (8-panel SVG plot comparing HotSpot ground truth and all three frozen models across `Core_0_L0`..`Core_7_L0`).

---

## 2. Unseen C-01C Asynchronous Power Schedule Summary

Unlike `C-01A` (constant power) and `C-01B` (4 synchronous chip-wide phases), `C-01C` switches each of the 8 active cores on an independent deterministic schedule combining short 10–20 step ($0.10\text{–}0.20\text{ s}$) bursts and longer 40–60 step ($0.40\text{–}0.60\text{ s}$) holds, producing **27 distinct 8-core power vectors** and **26 asynchronous switching boundaries**:

| Core | Type (Bounds) | Segment 1 | Segment 2 | Segment 3 | Segment 4 | Segment 5 | Segment 6 | Mean Power |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Core_0_L0`** | Big (`10–20 W`) | Rows 1–40 (`40`): **12.0 W** | Rows 41–55 (`15`): **19.5 W** | Rows 56–100 (`45`): **11.0 W** | Rows 101–120 (`20`): **18.0 W** | Rows 121–170 (`50`): **13.5 W** | Rows 171–200 (`30`): **16.5 W** | **13.99 W** |
| **`Core_1_L0`** | Big (`10–20 W`) | Rows 1–20 (`20`): **18.5 W** | Rows 21–70 (`50`): **11.5 W** | Rows 71–85 (`15`): **10.0 W** | Rows 86–140 (`55`): **19.0 W** | Rows 141–155 (`15`): **12.5 W** | Rows 156–200 (`45`): **14.5 W** | **14.90 W** |
| **`Core_2_L0`** | Little (`5–10 W`) | Rows 1–50 (`50`): **5.5 W** | Rows 51–60 (`10`): **9.8 W** | Rows 61–105 (`45`): **6.2 W** | Rows 106–120 (`15`): **9.2 W** | Rows 121–160 (`40`): **5.8 W** | Rows 161–200 (`40`): **8.4 W** | **6.79 W** |
| **`Core_3_L0`** | Little (`5–10 W`) | Rows 1–15 (`15`): **9.5 W** | Rows 16–60 (`45`): **5.2 W** | Rows 61–80 (`20`): **8.8 W** | Rows 81–140 (`60`): **6.0 W** | Rows 141–160 (`20`): **9.6 W** | Rows 161–200 (`40`): **7.0 W** | **6.92 W** |
| **`Core_4_L0`** | Little (`5–10 W`) | Rows 1–60 (`60`): **6.5 W** | Rows 61–75 (`15`): **9.9 W** | Rows 76–115 (`40`): **5.4 W** | Rows 116–125 (`10`): **9.4 W** | Rows 126–175 (`50`): **7.2 W** | Rows 176–200 (`25`): **5.6 W** | **6.74 W** |
| **`Core_5_L0`** | Little (`5–10 W`) | Rows 1–30 (`30`): **7.5 W** | Rows 31–50 (`20`): **9.7 W** | Rows 51–100 (`50`): **5.5 W** | Rows 101–115 (`15`): **5.0 W** | Rows 116–160 (`45`): **8.9 W** | Rows 161–200 (`40`): **6.4 W** | **7.13 W** |
| **`Core_6_L0`** | Little (`5–10 W`) | Rows 1–10 (`10`): **9.9 W** | Rows 11–60 (`50`): **5.8 W** | Rows 61–75 (`15`): **9.5 W** | Rows 76–120 (`45`): **6.6 W** | Rows 121–140 (`20`): **10.0 W** | Rows 141–200 (`60`): **5.3 W** | **6.73 W** |
| **`Core_7_L0`** | Little (`5–10 W`) | Rows 1–45 (`45`): **6.0 W** | Rows 46–65 (`20`): **9.3 W** | Rows 66–120 (`55`): **5.6 W** | Rows 121–135 (`15`): **9.7 W** | Rows 136–180 (`45`): **6.8 W** | Rows 181–200 (`20`): **8.6 W** | **6.94 W** |

* **Passive Blocks**: `FILL_0_L0`, `FILL_1_L0`, `FILL_2_L0` = `0.0 W` in all 200 rows.
* **Total Chip Power**: Ranges from **`56.3 W`** to **`82.7 W`** (mean **`70.14 W`**).

---

## 3. Overall Model Comparison on Unseen `C-01C` vs. Training (`C-01A` / `C-01B`)

| Model Case | **Unseen C-01C MSE** ($^\circ\text{C}^2$) | **Unseen C-01C RMSE** (°C) | **Unseen C-01C MAE** (°C) | **Unseen C-01C Max Err** (°C) | Worst-Case Error Location *(Core, Step, Time)* | Train C-01A RMSE (°C) | Train C-01B RMSE (°C) | Train Combined RMSE (°C) | 200-Step Inference Median (µs) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Case 3: Joint (`A + B`)** | **`48.3004`** | **`6.9498`** | **`5.6400`** | `20.0001` | `Core_6_L0`, Step 6 ($0.06\text{ s}$) | 8.1308 | 7.7058 | **7.9212** | **161.76 µs** *(0.81 µs/step)* |
| **Case 1: Sequential (`A -> B`)** | `48.4172` | `6.9583` | `5.6561` | **`19.9261`** | `Core_6_L0`, Step 5 ($0.05\text{ s}$) | 8.2700 | **7.6643** | 7.9729 | 168.90 µs *(0.84 µs/step)* |
| **Case 2: Sequential (`B -> A`)** | `48.8887` | `6.9920` | `5.6800` | `20.0564` | `Core_6_L0`, Step 7 ($0.07\text{ s}$) | **8.1060** | 7.7742 | 7.9419 | 163.14 µs *(0.82 µs/step)* |

---

## 4. Time-Windowed Error Breakdown on Unseen `C-01C`

*(Indexing convention: Step $s \in \{1,\dots,200\}$ corresponds to timestamp $t = 0.01 s$ seconds at the end of row $s$. All step ranges below are **inclusive** on both endpoints, partitioning the 200 steps into $10 + 40 + 50 + 100 = 200$ steps.)*

| Time Window | Inclusive Step Range | **Case 1 (`A -> B`)**<br>MSE \| RMSE \| MAE \| Max | **Case 2 (`B -> A`)**<br>MSE \| RMSE \| MAE \| Max | **Case 3 (`Joint A+B`)**<br>MSE \| RMSE \| MAE \| Max | Dominant Physical Error Source |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **`0.00–0.10 s`** *(First 0.1 s)* | Steps `1..10` *(10 steps)* | **`186.93`** \| **`13.67 °C`** \| **`13.08 °C`** \| **`19.93 °C`** | `188.99` \| `13.75 °C` \| `13.14 °C` \| `20.06 °C` | `188.19` \| `13.72 °C` \| `13.12 °C` \| `20.00 °C` | Severe under-prediction of HotSpot's fast 10-ms silicon heating jump from $45^\circ\text{C}$ to $51\text{–}66^\circ\text{C}$ |
| **`0.10–0.50 s`** | Steps `11..50` *(40 steps)* | **`95.95`** \| **`9.80 °C`** \| **`9.44 °C`** \| **`16.53 °C`** | `102.63` \| `10.13 °C` \| `9.74 °C` \| `16.73 °C` | `100.00` \| `10.00 °C` \| `9.63 °C` \| `16.65 °C` | One-speed curve (`46–52 °C`) still climbing below HotSpot (`53–65 °C`) while missing fast bursts/cooling dips |
| **`0.50–1.00 s`** | Steps `51..100` *(50 steps)* | **`37.14`** \| **`6.09 °C`** \| **`5.04 °C`** \| **`13.02 °C`** | `45.63` \| `6.75 °C` \| `5.72 °C` \| `14.03 °C` | `42.12` \| `6.49 °C` \| `5.45 °C` \| `13.64 °C` | One-speed trajectory approaches and crosses HotSpot around $t \approx 0.9\text{–}1.1\text{ s}$ |
| **`1.00–2.00 s`** | Steps `101..200` *(100 steps)* | `21.19` \| `4.60 °C` \| `3.71 °C` \| `11.73 °C` | **`15.01`** \| **`3.87 °C`** \| **`3.29 °C`** \| **`9.11 °C`** | `16.72` \| `4.09 °C` \| `3.39 °C` \| `10.14 °C` | Systematic late-stage over-prediction: one-speed drifts up to $62\text{–}75^\circ\text{C}$ toward $T_{\text{ss}} \approx 129\text{–}137^\circ\text{C}$ while HotSpot stays in $57\text{–}70^\circ\text{C}$ |

---

## 5. Per-Core Unseen `C-01C` Error Table (All Three Cases)

| Core | HotSpot C-01C Range<br>*(Min .. Max, Final 2.0s)* | **Case 1 (`A -> B`)**<br>RMSE \| MAE \| Max *(Step)* \| Final Pred | **Case 2 (`B -> A`)**<br>RMSE \| MAE \| Max *(Step)* \| Final Pred | **Case 3 (`Joint A+B`)**<br>RMSE \| MAE \| Max *(Step)* \| Final Pred |
| :--- | :---: | :---: | :---: | :---: |
| **`Core_0_L0`** *(Big)* | `51.06 .. 58.52 °C`<br>*(End: 58.52 °C)* | `4.1178 °C` \| **`3.4449 °C`**<br>Max `8.41 °C` *(s=42)* \| End `62.12 °C` | `4.1333 °C` \| `3.5334 °C`<br>Max **`8.16 °C`** *(s=42)* \| End `63.19 °C` | **`4.1158 °C`** \| `3.4930 °C`<br>Max `8.25 °C` *(s=42)* \| End `62.79 °C` |
| **`Core_1_L0`** *(Big)* | `53.19 .. 59.30 °C`<br>*(End: 57.68 °C)* | `4.6959 °C` \| `4.1508 °C`<br>Max `9.79 °C` *(s=12)* \| End `62.27 °C` | `4.6864 °C` \| **`4.1431 °C`**<br>Max **`9.71 °C`** *(s=10)* \| End `63.43 °C` | **`4.6779 °C`** \| `4.1462 °C`<br>Max `9.74 °C` *(s=10)* \| End `63.00 °C` |
| **`Core_2_L0`** *(Little)* | `55.98 .. 65.35 °C`<br>*(End: 64.72 °C)* | **`6.2994 °C`** \| `5.4143 °C`<br>Max **`11.57 °C`** *(s=51)* \| End `71.23 °C` | `6.4091 °C` \| **`5.2185 °C`**<br>Max `12.24 °C` *(s=51)* \| End `69.04 °C` | `6.3333 °C` \| `5.2716 °C`<br>Max `11.98 °C` *(s=51)* \| End `69.89 °C` |
| **`Core_3_L0`** *(Little)* | `58.55 .. 67.28 °C`<br>*(End: 64.49 °C)* | `7.6504 °C` \| **`6.0157 °C`**<br>Max **`17.56 °C`** *(s=8)* \| End `73.73 °C` | `7.7034 °C` \| `6.1945 °C`<br>Max `17.71 °C` *(s=9)* \| End `71.37 °C` | **`7.6500 °C`** \| `6.0691 °C`<br>Max `17.65 °C` *(s=8)* \| End `72.29 °C` |
| **`Core_4_L0`** *(Little)* | `56.83 .. 66.34 °C`<br>*(End: 61.75 °C)* | `7.1499 °C` \| `5.9057 °C`<br>Max **`12.47 °C`** *(s=8)* \| End `71.30 °C` | `7.1527 °C` \| `5.8621 °C`<br>Max `12.90 °C` *(s=61)* \| End `69.16 °C` | **`7.1228 °C`** \| **`5.8335 °C`**<br>Max `12.59 °C` *(s=61)* \| End `69.99 °C` |
| **`Core_5_L0`** *(Little)* | `59.37 .. 66.89 °C`<br>*(End: 63.27 °C)* | **`8.0076 °C`** \| **`6.3861 °C`**<br>Max **`15.08 °C`** *(s=6)* \| End `72.95 °C` | `8.0640 °C` \| `6.5745 °C`<br>Max `15.20 °C` *(s=31)* \| End `70.51 °C` | `8.0086 °C` \| `6.4294 °C`<br>Max `15.15 °C` *(s=6)* \| End `71.46 °C` |
| **`Core_6_L0`** *(Little)* | `60.34 .. 70.61 °C`<br>*(End: 63.70 °C)* | `9.0440 °C` \| **`7.8086 °C`**<br>Max **`19.93 °C`** *(s=5)* \| End `75.43 °C` | `8.9994 °C` \| `7.8719 °C`<br>Max `20.06 °C` *(s=7)* \| End `72.81 °C` | **`8.9816 °C`** \| `7.8487 °C`<br>Max `20.00 °C` *(s=6)* \| End `73.84 °C` |
| **`Core_7_L0`** *(Little)* | `57.62 .. 68.63 °C`<br>*(End: 65.92 °C)* | **`7.2858 °C`** \| `6.1230 °C`<br>Max **`12.99 °C`** *(s=7)* \| End `72.89 °C` | `7.3800 °C` \| `6.0417 °C`<br>Max `13.37 °C` *(s=61)* \| End `70.48 °C` | `7.3081 °C` \| **`6.0285 °C`**<br>Max `13.11 °C` *(s=46)* \| End `71.42 °C` |
