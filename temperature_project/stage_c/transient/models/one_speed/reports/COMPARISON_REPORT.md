# Stage C — Step 3: Comparison Report of Three Calibration Strategies (One-Speed Predictor)

## 1. Model Definition & Fixed Stage A Resistance Matrix

The discrete-time one-speed model predicts the 8-core silicon temperature vector $T[k] \in \mathbb{R}^8$ ($^\circ\text{C}$) at step $k \in \{0, \dots, 199\}$ ($\Delta t = 0.01\text{ s}$) starting independently at $T[0] = 45.0^\circ\text{C}$ for each sequence:

$$T_{\text{ss}}(P[k]) = 45.0 + R \, P[k], \qquad T[k+1] = T[k] + \alpha \odot \left(T_{\text{ss}}(P[k]) - T[k]\right)$$

$$\alpha_i = 1 - \exp\!\left(-\frac{\Delta t}{\tau_i}\right), \qquad \tau_i = \exp(\theta_i) > 0$$

* **Fixed Stage A Matrix $R$**: Loaded read-only from `dataset/Sample_dataset/2D_floorplans/Style_1/fp_001/generated_samples/thermal_matrix_fp001.csv` (`771` bytes, 64 `float64` entries).
* **Optimizer**: `scipy.optimize.minimize` with `L-BFGS-B` and exact analytical gradients (`jac=True`) in log-space $\theta_i = \ln(\tau_i)$, initialized deterministically at $\tau^{(0)}_i = 1.0\text{ s}$ ($\theta^{(0)}_i = 0.0$) with bounds $\tau_i \in [10^{-4}, 10^4]\text{ s}$.

---

## 2. Fitted Parameters (`tau` and `alpha`) Across All Strategies

| Core | Type | **Case 1 Intermediate**<br>*(Fit on C-01A only)*<br>$\tau_i$ (s) / $\alpha_i$ | **Case 1 Final (`A -> B`)**<br>*(Refined on C-01B only)*<br>$\tau_i$ (s) / $\alpha_i$ | **Case 2 Intermediate**<br>*(Fit on C-01B only)*<br>$\tau_i$ (s) / $\alpha_i$ | **Case 2 Final (`B -> A`)**<br>*(Refined on C-01A only)*<br>$\tau_i$ (s) / $\alpha_i$ | **Case 3 Final (`Joint A+B`)**<br>*($0.5 L_A + 0.5 L_B$)*<br>$\tau_i$ (s) / $\alpha_i$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Core_0_L0`** | Big | `8.209287 s`<br>`0.00121739` | **`8.787857 s`**<br>`0.00113729` | `8.787859 s`<br>`0.00113729` | **`8.209286 s`**<br>`0.00121739` | **`8.417452 s`**<br>`0.00118730` |
| **`Core_1_L0`** | Big | `8.134487 s`<br>`0.00122858` | **`8.750712 s`**<br>`0.00114211` | `8.750710 s`<br>`0.00114211` | **`8.134486 s`**<br>`0.00122858` | **`8.355343 s`**<br>`0.00119612` |
| **`Core_2_L0`** | Little | `6.422935 s`<br>`0.00155571` | **`5.795244 s`**<br>`0.00172406` | `5.795244 s`<br>`0.00172407` | **`6.422936 s`**<br>`0.00155571` | **`6.166260 s`**<br>`0.00162041` |
| **`Core_3_L0`** | Little | `5.886860 s`<br>`0.00169726` | **`5.312731 s`**<br>`0.00188050` | `5.312730 s`<br>`0.00188050` | **`5.886860 s`**<br>`0.00169726` | **`5.651844 s`**<br>`0.00176777` |
| **`Core_4_L0`** | Little | `6.379558 s`<br>`0.00156628` | **`5.770074 s`**<br>`0.00173158` | `5.770073 s`<br>`0.00173158` | **`6.379558 s`**<br>`0.00156628` | **`6.130790 s`**<br>`0.00162978` |
| **`Core_5_L0`** | Little | `6.099265 s`<br>`0.00163820` | **`5.469840 s`**<br>`0.00182654` | `5.469840 s`<br>`0.00182654` | **`6.099266 s`**<br>`0.00163820` | **`5.840426 s`**<br>`0.00171074` |
| **`Core_6_L0`** | Little | `5.594737 s`<br>`0.00178580` | **`5.016057 s`**<br>`0.00199161` | `5.016058 s`<br>`0.00199161` | **`5.594737 s`**<br>`0.00178580` | **`5.356404 s`**<br>`0.00186518` |
| **`Core_7_L0`** | Little | `6.092350 s`<br>`0.00164006` | **`5.471279 s`**<br>`0.00182606` | `5.471279 s`<br>`0.00182606` | **`6.092350 s`**<br>`0.00164006` | **`5.837236 s`**<br>`0.00171167` |

---

## 3. Training Error & Performance Comparison Table

*(Note: C-01A and C-01B are calibration sequences; all errors below are **training errors**, not unseen test errors.)*

| Strategy / Checkpoint | Calib. Time (ms) | 200-Step Inference Median (µs) | C-01A MSE ($^\circ\text{C}^2$) | C-01A RMSE (°C) | C-01A MAE (°C) | C-01A Max Err (°C) | C-01B MSE ($^\circ\text{C}^2$) | C-01B RMSE (°C) | C-01B MAE (°C) | C-01B Max Err (°C) | Combined Loss $0.5(L_A+L_B)$ | Combined RMSE (°C) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Case 1 Step 1** *(Fit A only)* | 25.59 | — | **65.7077** | **8.1060** | **6.7443** | 17.6560 | 60.4389 | 7.7742 | **6.2178** | 18.4631 | 63.0733 | 7.9419 |
| **Case 1 Final (`A -> B`)** | 39.12 *(25.6+13.5)* | 165.28 *(0.83 µs/step)* | 68.3933 | 8.2700 | 6.9831 | **17.5082** | **58.7421** | **7.6643** | 6.5592 | **17.7681** | 63.5677 | 7.9729 |
| **Case 2 Step 1** *(Fit B only)* | 40.58 | — | 68.3933 | 8.2700 | 6.9831 | **17.5082** | **58.7421** | **7.6643** | 6.5592 | **17.7681** | 63.5677 | 7.9729 |
| **Case 2 Final (`B -> A`)** | 57.24 *(40.6+16.7)* | 166.81 *(0.83 µs/step)* | **65.7077** | **8.1060** | **6.7443** | 17.6560 | 60.4389 | 7.7742 | **6.2178** | 18.4631 | 63.0733 | 7.9419 |
| **Case 3 Final (`Joint A+B`)** | 72.89 | 163.35 *(0.82 µs/step)* | 66.1103 | 8.1308 | 6.8089 | 17.5943 | 59.3794 | 7.7058 | 6.3236 | 18.1941 | **62.7449** | **7.9212** |

---

## 4. Key Findings

1. **Sequential Optimization Completely Overwrites Prior Fit (Strict Convexity Per Core)**:
   * Because $T_{\text{ss}}(P[k]) = 45 + R P[k]$ uses the fixed matrix $R$, the recurrence for each core $i$ depends only on $\alpha_i$ ($\tau_i$) and is strictly unimodal over the 200-step horizon.
   * Consequently, in **Case 1 (`A -> B`)**, refining on `C-01B` only converges to the **exact same global optimum on `C-01B`** as **Case 2 Step 1** (`max |Δτ| = 1.90e-6 s`).
   * Conversely, in **Case 2 (`B -> A`)**, refining on `C-01A` only converges to the **exact same global optimum on `C-01A`** as **Case 1 Step 1** (`max |Δτ| = 7.65e-7 s`).
   * Only **Case 3 (`Joint A+B`)** retains information from both trajectories simultaneously, achieving the lowest combined training loss (`62.7449 °C²`, combined RMSE `7.9212 °C`).
2. **Structural Limitation of the One-Speed Model (`~7.7–8.3 °C` RMSE)**:
   * HotSpot's 3D grid + package solver exhibits both a **sub-10ms silicon die jump** (`+10 to +17 °C` in step 1 of C-01A; `±5 to ±10.7 °C` at step transitions in C-01B) and a **~146-second heatsink warm-up** toward a high steady-state equilibrium (`151–159 °C` in C-01A).
   * A single first-order exponential bridging $45^\circ\text{C}$ to $T_{\text{ss}} \approx 151\text{–}159^\circ\text{C}$ is forced to compromise with $\tau_i \approx 5.0\text{–}8.8\text{ s}$ ($\alpha_i \approx 0.0011\text{–}0.0020$). As a result, it **under-predicts early temperatures** (starting as a slow ramp from $45^\circ\text{C}$ instead of jumping to $55\text{–}62^\circ\text{C}$ at $t = 0.01\text{ s}$), crosses HotSpot around $t \approx 0.9\text{ s}$, and **over-predicts late temperatures** (reaching $70\text{–}79^\circ\text{C}$ at $t = 2.0\text{ s}$ instead of flattening near $61\text{–}69^\circ\text{C}$), while also smoothing out the sharp cooling/heating steps in `C-01B`.
3. **Model Footprint & Speed**:
   * **Transient-only parameters**: `8` `float64` values = **`64 B` raw binary** (`316 B` CSV).
   * **Reused Stage A resistance matrix $R$**: `64` `float64` values = **`512 B` raw binary** (`771 B` CSV).
   * **Total packaged runtime parameters**: `72` `float64` values = **`576 B` raw binary** (`1,087 B` CSV).
   * **200-step inference latency**: **`~163–167 µs` median** (`~0.82 µs` per step), achieving a **`~2,780,000×` speedup** over HotSpot's `~456–465 s` transient grid simulation.
