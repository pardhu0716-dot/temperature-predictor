# Stage C — Step 5A: Two-Speed Transient Model Calibration Report

## 1. Model Architecture & Physical Constraints

For each core $i \in \{0,\dots,7\}$ and time step $k \in \{0,\dots,199\}$ ($\Delta t = 0.01\text{ s}$):
$$D[k] = R \, P[k], \qquad \text{Fast\_target}_i[k] = \beta_i D_i[k], \qquad \text{Slow\_target}_i[k] = (1 - \beta_i) D_i[k]$$
$$F_i[k+1] = F_i[k] + \alpha_{\text{fast},i}(\text{Fast\_target}_i[k] - F_i[k]), \qquad S_i[k+1] = S_i[k] + \alpha_{\text{slow},i}(\text{Slow\_target}_i[k] - S_i[k])$$
$$T_i[k+1] = 45.0 + F_i[k+1] + S_i[k+1], \qquad F_i[0] = S_i[0] = 0.0^\circ\text{C}$$

* **Fitted Transient Parameters**: `24` (`8` $\beta_i$, `8` $\tau_{\text{fast},i}$, `8` $\tau_{\text{slow},i}$), satisfying $0 < \beta_i < 1$ and $0 < \tau_{\text{fast},i} < \tau_{\text{slow},i}$.
* **Fixed Stage A Matrix $R$**: `64` resistance entries (`512 B` raw `float64`, `771 B` CSV) from `Style_1/fp_001`.
* **Calibration Data**: Only `C-01A` and `C-01B` were used. `C-01C` was completely excluded (`c01c_used: false`).

---

## 2. Fitted Parameters (`beta`, `tau_fast`, `tau_slow`) Across All Strategies

| Core | Type | **Case 1 Intermediate**<br>*(Fit on C-01A only)*<br>$\beta_i$ \| $\tau_{\text{fast},i}$ \| $\tau_{\text{slow},i}$ | **Case 1 Final (`A -> B`)**<br>*(Refined on C-01B only)*<br>$\beta_i$ \| $\tau_{\text{fast},i}$ \| $\tau_{\text{slow},i}$ | **Case 2 Intermediate**<br>*(Fit on C-01B only)*<br>$\beta_i$ \| $\tau_{\text{fast},i}$ \| $\tau_{\text{slow},i}$ | **Case 2 Final (`B -> A`)**<br>*(Refined on C-01A only)*<br>$\beta_i$ \| $\tau_{\text{fast},i}$ \| $\tau_{\text{slow},i}$ | **Case 3 Final (`Joint A+B`)**<br>*($0.5 L_A + 0.5 L_B$)*<br>$\beta_i$ \| $\tau_{\text{fast},i}$ \| $\tau_{\text{slow},i}$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Core_0_L0`** | Big | `0.118227`<br>`0.010384 s` \| `41.0539 s` | **`0.107766`**<br>**`0.013335 s`** \| **`43.0200 s`** | `0.107766`<br>`0.013335 s` \| `43.0200 s` | **`0.118227`**<br>**`0.010384 s`** \| **`41.0539 s`** | **`0.113447`**<br>**`0.011753 s`** \| **`40.5739 s`** |
| **`Core_1_L0`** | Big | `0.119848`<br>`0.009032 s` \| `41.6207 s` | **`0.108770`**<br>**`0.011124 s`** \| **`43.8092 s`** | `0.108770`<br>`0.011124 s` \| `43.8092 s` | **`0.119848`**<br>**`0.009032 s`** \| **`41.6207 s`** | **`0.114789`**<br>**`0.010018 s`** \| **`41.1059 s`** |
| **`Core_2_L0`** | Little | `0.153964`<br>`0.007701 s` \| `40.0690 s` | **`0.163086`**<br>**`0.006991 s`** \| **`35.1062 s`** | `0.163086`<br>`0.006991 s` \| `35.1062 s` | **`0.153964`**<br>**`0.007701 s`** \| **`40.0690 s`** | **`0.158313`**<br>**`0.007279 s`** \| **`39.0622 s`** |
| **`Core_3_L0`** | Little | `0.167751`<br>`0.007963 s` \| `38.9145 s` | **`0.177402`**<br>**`0.007212 s`** \| **`33.9424 s`** | `0.177402`<br>`0.007212 s` \| `33.9424 s` | **`0.167751`**<br>**`0.007963 s`** \| **`38.9145 s`** | **`0.172355`**<br>**`0.007517 s`** \| **`37.9080 s`** |
| **`Core_4_L0`** | Little | `0.154610`<br>`0.008166 s` \| `39.4155 s` | **`0.163433`**<br>**`0.007344 s`** \| **`34.6430 s`** | `0.163433`<br>`0.007344 s` \| `34.6430 s` | **`0.154610`**<br>**`0.008166 s`** \| **`39.4155 s`** | **`0.158812`**<br>**`0.007679 s`** \| **`38.4238 s`** |
| **`Core_5_L0`** | Little | `0.162905`<br>`0.006350 s` \| `40.6497 s` | **`0.173252`**<br>**`0.005878 s`** \| **`35.2037 s`** | `0.173252`<br>`0.005878 s` \| `35.2037 s` | **`0.162905`**<br>**`0.006350 s`** \| **`40.6497 s`** | **`0.167854`**<br>**`0.006066 s`** \| **`39.6126 s`** |
| **`Core_6_L0`** | Little | `0.177191`<br>`0.006481 s` \| `39.6178 s` | **`0.188200`**<br>**`0.005998 s`** \| **`34.1238 s`** | `0.188200`<br>`0.005998 s` \| `34.1238 s` | **`0.177191`**<br>**`0.006481 s`** \| **`39.6178 s`** | **`0.182462`**<br>**`0.006190 s`** \| **`38.5826 s`** |
| **`Core_7_L0`** | Little | `0.162692`<br>`0.006577 s` \| `40.0482 s` | **`0.172838`**<br>**`0.006064 s`** \| **`34.7730 s`** | `0.172838`<br>`0.006064 s` \| `34.7730 s` | **`0.162692`**<br>**`0.006577 s`** \| **`40.0482 s`** | **`0.167542`**<br>**`0.006269 s`** \| **`39.0274 s`** |

---

## 3. Training Error & Performance Comparison Table (Two-Speed vs. One-Speed)

| Model & Strategy | Calib. Time (ms) | 200-Step Inference Median (µs) | C-01A MSE ($^\circ\text{C}^2$) | C-01A RMSE (°C) | C-01A MAE (°C) | C-01A Max Err (°C) | C-01B MSE ($^\circ\text{C}^2$) | C-01B RMSE (°C) | C-01B MAE (°C) | C-01B Max Err (°C) | Combined Loss $0.5(L_A+L_B)$ | Combined RMSE (°C) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Two-Speed Case 1 Step 1** *(Fit A)* | 374.97 | — | **0.1978** | **0.4447** | **0.3191** | **2.2585** | 1.4939 | 1.2222 | 1.1152 | 2.7017 | 0.8458 | 0.9197 |
| **Two-Speed Case 1 Final (`A -> B`)** | **414.93** | **395.55 µs** *(1.98 µs/step)* | 2.1293 | 1.4592 | 1.3802 | 3.6179 | **0.1879** | **0.4335** | **0.3384** | **1.6504** | 1.1586 | 1.0764 |
| **Two-Speed Case 2 Step 1** *(Fit B)* | 323.41 | — | 2.1293 | 1.4592 | 1.3802 | 3.6178 | **0.1879** | **0.4335** | **0.3384** | **1.6504** | 1.1586 | 1.0764 |
| **Two-Speed Case 2 Final (`B -> A`)** | **370.02** | **387.73 µs** *(1.94 µs/step)* | **0.1978** | **0.4447** | **0.3191** | **2.2585** | 1.4939 | 1.2222 | 1.1152 | 2.7017 | 0.8458 | 0.9197 |
| **Two-Speed Case 3 Final (`Joint A+B`)** | **377.89** | **390.68 µs** *(1.95 µs/step)* | 0.5112 | 0.7150 | 0.5790 | 2.8596 | 0.6500 | 0.8062 | 0.7051 | 2.1618 | **0.5806** | **0.7620** |
| *One-Speed Case 3 Final (`Joint A+B`)* | *72.89* | *163.35 µs* | *66.1103* | *8.1308* | *6.8089* | *17.5943* | *59.3794* | *7.7058* | *6.3236* | *18.1941* | *62.7449* | *7.9212* |

* **Massive Training Error Reduction vs. One-Speed**:
  * **Case 1 Final (`A -> B`) on C-01B**: RMSE drops from `7.6643 °C` to **`0.4335 °C`** (**`17.68×` lower RMSE**; Max Error drops from `17.77 °C` to **`1.65 °C`**).
  * **Case 2 Final (`B -> A`) on C-01A**: RMSE drops from `8.1060 °C` to **`0.4447 °C`** (**`18.23×` lower RMSE**; Max Error drops from `17.66 °C` to **`2.26 °C`**).
  * **Case 3 Final (`Joint A + B`) Combined**: Combined RMSE drops from `7.9212 °C` to **`0.7620 °C`** (**`10.40×` lower RMSE**, **`108.1×` lower MSE** from `62.74 °C²` down to `0.5806 °C²`), achieving `0.7150 °C` RMSE on C-01A and `0.8062 °C` RMSE on C-01B.
  * This accuracy gain occurs because the two-speed model allocates ~11–18% of the steady-state temperature rise to the millisecond fast branch ($\tau_{\text{fast}} \approx 6\text{–}13\text{ ms}$) and ~82–89% to the slow package branch ($\tau_{\text{slow}} \approx 34\text{–}44\text{ s}$).
