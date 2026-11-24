# Stage C — Step 5B: Frozen Two-Speed Unseen Evaluation Report (`Pilot C-01C`)

## 1. Executive Summary

We evaluated the three frozen two-speed (dual-RC) parameter sets calibrated in Step 5A (`Case 1: A -> B`, `Case 2: B -> A`, and `Case 3: Joint A+B`) on the unseen asynchronous 200-step transient dataset **Pilot `C-01C`** without any retraining, fine-tuning, or parameter selection on `C-01C`.

### Headline Results (Primary Model: Case 3 Joint `A + B`)
* **Unseen `C-01C` MSE**: Drops from **`48.3004 °C²`** (One-Speed Case 3) to **`2.7417 °C²`** (Two-Speed Case 3) — a **`17.62×` reduction in MSE**.
* **Unseen `C-01C` RMSE**: Drops from **`6.9498 °C`** to **`1.6558 °C`** — a **`4.20×` improvement** (`-5.2941 °C`).
* **Unseen `C-01C` MAE**: Drops from **`5.6400 °C`** to **`1.2829 °C`** — a **`4.40×` improvement** (`-4.3571 °C`).
* **Unseen `C-01C` Maximum Error**: Drops from **`20.0001 °C`** to **`4.8773 °C`** (`4.2980 °C` in Case 1) — a **`4.10×` to `4.64×` reduction in worst-case error**.
* **200-Step Prediction Latency**: **`411.48 µs` median** (`2.06 µs/step`), achieving a **`1,118,890×` speedup** over HotSpot's `460.40 s` grid simulation.
* **Model Storage Size**: **`192 B` raw `float64`** for the 24 transient parameters (`704 B` total packaged with the 64-entry Stage A resistance matrix $R$).

---

## 2. Overall Unseen `C-01C` Comparison (Two-Speed vs. One-Speed & Training vs. Unseen)

| Model & Strategy | **Unseen C-01C MSE** ($^\circ\text{C}^2$) | **Unseen C-01C RMSE** (°C) | **Unseen C-01C MAE** (°C) | **Unseen C-01C Max Err** (°C) | Worst-Case Location *(Core, Step, Time)* | Train C-01A RMSE (°C) | Train C-01B RMSE (°C) | Train Combined RMSE (°C) | 200-Step Latency Median (µs) | Raw `float64` Size *(Transient / Total)* |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Two-Speed Case 3 (`Joint A+B`)** | **`2.7417`** | **`1.6558`** | **`1.2829`** | `4.8773` | `Core_4_L0`, Step 61 ($0.61\text{ s}$) | 0.7150 | 0.8062 | **0.7620** | 411.48 µs *(2.06 µs/step)* | **192 B** / **704 B** |
| **Two-Speed Case 1 (`A -> B`)** | `2.7589` | `1.6610` | `1.3113` | **`4.2980`** | `Core_5_L0`, Step 31 ($0.31\text{ s}$) | 1.4592 | **0.4335** | 1.0764 | 412.50 µs *(2.06 µs/step)* | **192 B** / **704 B** |
| **Two-Speed Case 2 (`B -> A`)** | `3.2601` | `1.8056` | `1.3780` | `5.3357` | `Core_4_L0`, Step 61 ($0.61\text{ s}$) | **0.4447** | 1.2222 | 0.9197 | **409.95 µs** *(2.05 µs/step)* | **192 B** / **704 B** |
| *One-Speed Case 3 (`Joint A+B`)* | *48.3004* | *6.9498* | *5.6400* | *20.0001* | *`Core_6_L0`, Step 6 ($0.06\text{ s}$)* | *8.1308* | *7.7058* | *7.9212* | *161.76 µs (0.81 µs/step)* | *64 B / 576 B* |
| *One-Speed Case 1 (`A -> B`)* | *48.4172* | *6.9583* | *5.6561* | *19.9261* | *`Core_6_L0`, Step 5 ($0.05\text{ s}$)* | *8.2700* | *7.6643* | *7.9729* | *168.90 µs (0.84 µs/step)* | *64 B / 576 B* |
| *One-Speed Case 2 (`B -> A`)* | *48.8887* | *6.9920* | *5.6800* | *20.0564* | *`Core_6_L0`, Step 7 ($0.07\text{ s}$)* | *8.1060* | *7.7742* | *7.9419* | *163.14 µs (0.82 µs/step)* | *64 B / 576 B* |

---

## 3. Per-Core Unseen `C-01C` Accuracy (Two-Speed vs. One-Speed)

| Core | Type | **One-Speed Case 3**<br>RMSE \| MAE \| Max Err | **Two-Speed Case 1 (`A->B`)**<br>RMSE \| MAE \| Max Err *(Step)* | **Two-Speed Case 2 (`B->A`)**<br>RMSE \| MAE \| Max Err *(Step)* | **Two-Speed Case 3 (`Joint`)**<br>RMSE \| MAE \| Max Err *(Step)* \| Final Err ($2.0\text{s}$) | RMSE Reduction *(Case 3 1-Spd / 2-Spd)* |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Core_0_L0`** | Big | `4.1158 °C` \| `3.4930 °C` \| `8.25 °C` | **`1.0647 °C`** \| **`0.8079 °C`** \| **`2.67 °C`** *(s=41)* | `1.3408 °C` \| `1.1218 °C` \| `3.55 °C` *(s=4)* | `1.1418 °C` \| `0.9277 °C` \| `3.03 °C` *(s=5)* \| **`-0.01 °C`** | **`3.60×`** |
| **`Core_1_L0`** | Big | `4.6779 °C` \| `4.1462 °C` \| `9.74 °C` | `1.2590 °C` \| **`0.9164 °C`** \| `3.19 °C` *(s=1)* | `1.2426 °C` \| `1.1141 °C` \| **`2.15 °C`** *(s=86)* | **`1.1505 °C`** \| `1.0039 °C` \| `2.58 °C` *(s=86)* \| `+0.81 °C` | **`4.07×`** |
| **`Core_2_L0`** | Little | `6.3333 °C` \| `5.2716 °C` \| `11.98 °C` | **`1.4461 °C`** \| **`1.1121 °C`** \| **`3.61 °C`** *(s=59)* | `1.6053 °C` \| `1.3350 °C` \| `4.53 °C` *(s=59)* | `1.4617 °C` \| `1.1672 °C` \| `4.14 °C` *(s=59)* \| `-1.11 °C` | **`4.33×`** |
| **`Core_3_L0`** | Little | `7.6500 °C` \| `6.0691 °C` \| `17.65 °C` | **`1.8618 °C`** \| `1.6304 °C` \| **`3.70 °C`** *(s=78)* | `2.0041 °C` \| `1.4137 °C` \| `4.75 °C` *(s=1)* | `1.8619 °C` \| **`1.4000 °C`** \| `4.27 °C` *(s=78)* \| `+0.52 °C` | **`4.11×`** |
| **`Core_4_L0`** | Little | `7.1228 °C` \| `5.8335 °C` \| `12.59 °C` | `1.7240 °C` \| `1.3099 °C` \| **`4.30 °C`** *(s=61)* | `1.7627 °C` \| `1.3072 °C` \| `5.34 °C` *(s=61)* | **`1.6657 °C`** \| **`1.2384 °C`** \| `4.88 °C` *(s=61)* \| `+1.49 °C` | **`4.28×`** |
| **`Core_5_L0`** | Little | `8.0086 °C` \| `6.4294 °C` \| `15.15 °C` | **`1.8402 °C`** \| `1.5533 °C` \| **`4.30 °C`** *(s=31)* | `2.1283 °C` \| `1.5906 °C` \| `5.28 °C` *(s=31)* | `1.9168 °C` \| **`1.4993 °C`** \| `4.83 °C` *(s=31)* \| `+0.97 °C` | **`4.18×`** |
| **`Core_6_L0`** | Little | `8.9816 °C` \| `7.8487 °C` \| `20.00 °C` | `2.1091 °C` \| `1.8247 °C` \| **`3.96 °C`** *(s=73)* | `2.1718 °C` \| **`1.6378 °C`** \| `5.18 °C` *(s=73)* | **`2.0301 °C`** \| `1.6710 °C` \| `4.66 °C` *(s=73)* \| `+2.05 °C` | **`4.42×`** |
| **`Core_7_L0`** | Little | `7.3081 °C` \| `6.0285 °C` \| `13.11 °C` | **`1.7284 °C`** \| **`1.3355 °C`** \| **`3.94 °C`** *(s=61)* | `1.9472 °C` \| `1.5036 °C` \| `5.10 °C` *(s=61)* | `1.7699 °C` \| `1.3558 °C` \| `4.59 °C` *(s=61)* \| `-1.22 °C` | **`4.13×`** |

---

## 4. Time-Windowed Error Table on Unseen `C-01C` (Two-Speed vs. One-Speed)

| Time Window *(Inclusive Steps)* | **One-Speed Case 3 (`Joint`)**<br>MSE \| RMSE \| MAE \| Max | **Two-Speed Case 1 (`A -> B`)**<br>MSE \| RMSE \| MAE \| Max *(Core, Step)* | **Two-Speed Case 2 (`B -> A`)**<br>MSE \| RMSE \| MAE \| Max *(Core, Step)* | **Two-Speed Case 3 (`Joint A+B`)**<br>MSE \| RMSE \| MAE \| Max *(Core, Step)* | Window RMSE Improvement *(Case 3)* |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`0.00–0.10 s`** *(Steps `1..10`)* | `188.19` \| `13.72 °C` \| `13.12 °C` \| `20.00 °C` | `3.96` \| `1.99 °C` \| `1.72 °C`<br>Max **`3.72 °C`** *(`Core_6_L0`, s=1)* | `4.24` \| `2.06 °C` \| `1.75 °C`<br>Max `5.11 °C` *(`Core_6_L0`, s=1)* | **`3.82`** \| **`1.95 °C`** \| **`1.67 °C`**<br>Max `4.40 °C` *(`Core_6_L0`, s=1)* | **`7.02×` lower RMSE** |
| **`0.10–0.50 s`** *(Steps `11..50`)* | `100.00` \| `10.00 °C` \| `9.63 °C` \| `16.65 °C` | **`2.03`** \| **`1.43 °C`** \| **`1.04 °C`**<br>Max **`4.30 °C`** *(`Core_5_L0`, s=31)* | `2.61` \| `1.61 °C` \| `1.19 °C`<br>Max `5.28 °C` *(`Core_5_L0`, s=31)* | `2.15` \| `1.47 °C` \| `1.09 °C`<br>Max `4.83 °C` *(`Core_5_L0`, s=31)* | **`6.82×` lower RMSE** |
| **`0.50–1.00 s`** *(Steps `51..100`)* | `42.12` \| `6.49 °C` \| `5.45 °C` \| `13.64 °C` | **`3.29`** \| **`1.81 °C`** \| **`1.36 °C`**<br>Max **`4.30 °C`** *(`Core_4_L0`, s=61)* | `5.15` \| `2.27 °C` \| `1.70 °C`<br>Max `5.34 °C` *(`Core_4_L0`, s=61)* | `4.12` \| `2.03 °C` \| `1.49 °C`<br>Max `4.88 °C` *(`Core_4_L0`, s=61)* | **`3.20×` lower RMSE** |
| **`1.00–2.00 s`** *(Steps `101..200`)* | `16.72` \| `4.09 °C` \| `3.39 °C` \| `10.14 °C` | `2.66` \| `1.63 °C` \| `1.35 °C`<br>Max `3.72 °C` *(`Core_7_L0`, s=118)* | `2.48` \| `1.57 °C` \| `1.26 °C`<br>Max `3.82 °C` *(`Core_6_L0`, s=138)* | **`2.18`** \| **`1.48 °C`** \| **`1.22 °C`**<br>Max **`3.27 °C`** *(`Core_3_L0`, s=143)* | **`2.77×` lower RMSE** |

---

## 5. Saved Plots & Physical Analysis of Remaining Limitations

### Saved SVG Visualization Suite (`reports/c01c_unseen/`)
1. [plot1_8core_hotspot_vs_onespeed_vs_twospeed.svg](plot1_8core_hotspot_vs_onespeed_vs_twospeed.svg) — 8-core trajectories comparing HotSpot ground truth, One-Speed Case 3, and Two-Speed Cases 1/2/3.
2. [plot2_overall_rmse_and_mae_bars.svg](plot2_overall_rmse_and_mae_bars.svg) — Bar chart of overall RMSE and MAE across all 6 models.
3. [plot3_per_core_rmse_comparison.svg](plot3_per_core_rmse_comparison.svg) — Grouped bar chart of per-core RMSE across all 8 cores.
4. [plot4_error_versus_time_curves.svg](plot4_error_versus_time_curves.svg) — Instantaneous 8-core MAE and peak core error vs. time $t \in [0.01, 2.00]\text{ s}$.
5. [plot5_model_size_and_latency_comparison.svg](plot5_model_size_and_latency_comparison.svg) — Raw `float64` model storage and 200-step inference latency comparison.

### Why Does Unseen `C-01C` RMSE (`1.66 °C`) Exceed Synchronous Training RMSE (`0.76 °C`)?
1. **Diagonal Fast-Fraction $\beta_i D_i[k]$ Coupling**:
   * In the two-speed model, the steady-state temperature rise vector is $D_i[k] = \sum_j R_{ij} P_j[k]$, where diagonal self-heating $R_{ii}$ and off-diagonal neighbor cross-coupling $R_{ij}$ ($i \neq j$) are summed first and then scaled by a **single scalar fast fraction $\beta_i$** ($\text{Fast\_target}_i[k] = \beta_i D_i[k]$).
   * Physically, **self-heating** ($P_i \to T_i$) occurs inside core $i$ within $\tau_{\text{self}} \sim 5\text{–}10\text{ ms}$, whereas **lateral cross-coupling from distant cores** ($P_j \to T_i$, $j \neq i$) must diffuse laterally across several millimeters of silicon and copper heat spreader, which takes $\tau_{\text{lateral}} \sim 100\text{–}500\text{ ms}$!
   * In `C-01A` and `C-01B`, all Big cores and all Little cores switched **synchronously in lockstep**, so self-heating and cross-coupling were perfectly collinear and a single effective $\beta_i$ could represent their combined jump (`0.43–0.81 °C` RMSE).
   * In unseen `C-01C`, cores switch **asynchronously**. When core $i$ switches by $+4.5\text{ W}$ while its 7 neighbors remain constant, $\Delta D_i = R_{ii} \Delta P_i$ is purely self-heating, which in HotSpot has a larger fast silicon jump fraction ($\sim 0.25\text{–}0.30$ of $R_{ii} \Delta P_i$) than the chip-wide average $\beta_i \approx 0.16\text{–}0.18$ (which was diluted by the slower off-diagonal $R_{ij}$ terms during synchronous calibration). This explains why the maximum error on `C-01C` (`~4.3–4.9 °C` at step 31 on `Core_5_L0` or step 61 on `Core_4_L0`) occurs right after an isolated single-core power jump!
2. **Intermediate Heat-Spreader Timescale ($\tau_{\text{med}} \sim 0.1\text{–}0.5\text{ s}$)**:
   * As noted in Step 5A, the two-speed model has a millisecond silicon pole ($\tau_{\text{fast}} \approx 6\text{–}13\text{ ms}$) and a multi-decade package pole ($\tau_{\text{slow}} \approx 34\text{–}44\text{ s}$), leaving a small gap in the intermediate $0.1\text{–}0.5\text{ s}$ lateral spreader diffusion window.
   * Even with these two physical simplifications, the 24-parameter two-speed model tracks every heating burst and cooling dip across all 8 cores with **`1.66 °C` overall RMSE** and **`1.28 °C` MAE** in **`411 µs`** (`704 B` total storage).
