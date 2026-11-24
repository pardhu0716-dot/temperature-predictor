# Stage C Step 7 — Checkpoint 1: Stage A Floorplan Inventory & Pilot Selection

## 1. Repository Inspection Scope & Findings

All **23 original Stage A 2D floorplans** under `dataset/Sample_dataset/2D_floorplans/` (`Style_1/fp_001..003`, `Style_2/fp_001..005`, `Style_3/fp_001..005`, and `Style_4/fp_001..010`) were inspected directly from their `.flp`, `_tim.flp`, `.lcf`, `_steady.ptrace`, `thermal_matrix_*.csv`, and `stage_a_summary_*.csv` files alongside `/home/pardhu/temperature_project/hotspot.config`.

### Explicit Dataset Distribution Findings
1. **Active Core Count ($N$) Distribution**:
   - **All 23 Stage A 2D floorplans have $N = 8$ active cores.**
   - **The Stage A collection does not contain floorplans with different active core counts ($N \neq 8$)**, nor does it contain different Big/Little compositions (every floorplan has `2` Big cores and `6` Little cores).
   - Per project instructions, no synthetic floorplans were invented to alter core counts. The generalized model architecture in Checkpoint 2 will still derive $N$ dynamically from floorplan metadata without hardcoding $N = 8$.
2. **Core-Size & Active Silicon Distribution**:
   - Across all 23 floorplans (`184` total active core instances), **Big cores** are uniformly `4.0 × 4.0 mm` (`16.0 mm²`, documented operating range `10.0–20.0 W`) and **Little cores** are uniformly `2.0 × 2.0 mm` (`4.0 mm²`, documented operating range `5.0–10.0 W`).
   - Total active silicon area is `56.0 mm²` in every floorplan.
3. **Core-ID & Block-Ordering Diversity (Critical Non-Uniformity)**:
   - In `Style_1` and `Style_4`, `Core_0_L0` and `Core_1_L0` are Big cores and cores are listed in numeric order `Core_0..Core_7`.
   - In **`Style_2`**, Big-core IDs are **permuted**: `Style_2/fp_001` (`Core_3, Core_7`), `Style_2/fp_002` (`Core_3, Core_5`), `Style_2/fp_003` (`Core_6, Core_7`), `Style_2/fp_005` (`Core_6, Core_7`).
   - In **`Style_3`**, core listing order in `.flp` is **non-numeric** (e.g., `Core_0_L0, Core_2_L0, Core_1_L0, Core_3_L0, ...`).
4. **Die Area, Aspect Ratio, Passive FILL Blocks, and Coupling Diversity**:
   - Die area spans **$3.27\times$**: from `60.0 mm²` (`10×6 mm`, `93.33%` active silicon) in `Style_2/fp_004..005` up to `196.0 mm²` (`14×14 mm`, `28.57%` active silicon) in `Style_4/fp_001..010`.
   - Aspect ratio spans from `0.429:1` (`6×14 mm`) and `0.500:1` (`7×14 mm`) to `2.333:1` (`14×6 mm`).
   - Passive `FILL` block count spans from **`1`** (`9` total blocks in `Style_2/fp_003..005`) up to **`17`** (`25` total blocks in `Style_4/fp_001`).
   - Big-to-Big center distance spans from `4.00 mm` (touching) to `11.66 mm` (opposite corners in `Style_4/fp_007`).
5. **R-Matrix & HotSpot Configuration Verification**:
   - All **23/23** floorplans have a calibrated `8×8` Stage A resistance matrix `thermal_matrix_fp*.csv` whose row and column headers match the exact `.flp` active-core order (`r_matrix_order_matches_flp = True`).
   - All **23/23** floorplans have valid `.lcf`, `_layer_0.flp`, `_tim.flp` (matching die dimensions), zero block overlaps, positive dimensions, and valid `hotspot.config` compatibility.

---

## 2. Complete Stage A 2D Floorplan Inventory (`23` Floorplans)

Full machine-readable tables are saved in:
- `stage_c/transient/multi_floorplan_pilot/inventory/stage_a_floorplan_inventory.csv`
- `stage_c/transient/multi_floorplan_pilot/inventory/stage_a_core_details.csv`
- `stage_c/transient/multi_floorplan_pilot/inventory/stage_a_inventory.json`

| Floorplan | Total Blocks | Active ($N$) | Big / Little | Passive `FILL` | Die W × H (mm) | Die Area ($\text{mm}^2$) | Active Frac | Big Core IDs | Big–Big Dist (mm) | $R$ Shape & Order Match | Off/Diag Sum Ratio | HotSpot Valid |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- | :---: | :---: | :---: | :---: |
| `Style_1/fp_001` *(Ref)* | 11 | 8 | 2 / 6 | 3 | `9.0 × 10.0` | 90.0 | 0.6222 | `Core_0, Core_1` | 4.00 | `8×8` (Yes) | 3.576 | Yes |
| `Style_1/fp_002` | 11 | 8 | 2 / 6 | 3 | `9.0 × 11.0` | 99.0 | 0.5657 | `Core_0, Core_1` | 4.00 | `8×8` (Yes) | 3.584 | Yes |
| `Style_1/fp_003` | 11 | 8 | 2 / 6 | 3 | `16.0 × 8.0` | 128.0 | 0.4375 | `Core_0, Core_1` | 4.00 | `8×8` (Yes) | 3.554 | Yes |
| `Style_2/fp_001` | 10 | 8 | 2 / 6 | 2 | `10.0 × 8.0` | 80.0 | 0.7000 | `Core_3, Core_7` | 4.00 | `8×8` (Yes) | 3.455 | Yes |
| `Style_2/fp_002` | 12 | 8 | 2 / 6 | 4 | `9.0 × 10.0` | 90.0 | 0.6222 | `Core_3, Core_5` | 4.00 | `8×8` (Yes) | 3.493 | Yes |
| **`Style_2/fp_003`** | **9** | **8** | **2 / 6** | **1** | **`12.0 × 6.0`** | **72.0** | **0.7778** | **`Core_6, Core_7`** | **4.00** | **`8×8` (Yes)** | **3.741** | **Yes** |
| `Style_2/fp_004` | 9 | 8 | 2 / 6 | 1 | `10.0 × 6.0` | 60.0 | 0.9333 | `Core_0, Core_1` | 4.00 | `8×8` (Yes) | 3.525 | Yes |
| `Style_2/fp_005` | 9 | 8 | 2 / 6 | 1 | `10.0 × 6.0` | 60.0 | 0.9333 | `Core_6, Core_7` | 4.00 | `8×8` (Yes) | 3.579 | Yes |
| **`Style_3/fp_001`** | **17** | **8** | **2 / 6** | **9** | **`7.0 × 14.0`** | **98.0** | **0.5714** | **`Core_0, Core_1`** | **8.00** | **`8×8` (Yes)** | **3.533** | **Yes** |
| `Style_3/fp_002` | 20 | 8 | 2 / 6 | 12 | `13.0 × 12.0` | 156.0 | 0.3590 | `Core_0, Core_1` | 5.00 | `8×8` (Yes) | 3.354 | Yes |
| `Style_3/fp_003` | 11 | 8 | 2 / 6 | 3 | `14.0 × 6.0` | 84.0 | 0.6667 | `Core_0, Core_1` | 8.00 | `8×8` (Yes) | 3.740 | Yes |
| `Style_3/fp_004` | 11 | 8 | 2 / 6 | 3 | `6.0 × 14.0` | 84.0 | 0.6667 | `Core_0, Core_1` | 6.00 | `8×8` (Yes) | 3.740 | Yes |
| `Style_3/fp_005` | 11 | 8 | 2 / 6 | 3 | `14.0 × 6.0` | 84.0 | 0.6667 | `Core_0, Core_1` | 6.00 | `8×8` (Yes) | 3.740 | Yes |
| `Style_4/fp_001` | 25 | 8 | 2 / 6 | 17 | `14.0 × 14.0` | 196.0 | 0.2857 | `Core_0, Core_1` | 10.44 | `8×8` (Yes) | 3.432 | Yes |
| `Style_4/fp_002` | 20 | 8 | 2 / 6 | 12 | `14.0 × 14.0` | 196.0 | 0.2857 | `Core_0, Core_1` | 7.81 | `8×8` (Yes) | 3.446 | Yes |
| `Style_4/fp_003` | 24 | 8 | 2 / 6 | 16 | `14.0 × 14.0` | 196.0 | 0.2857 | `Core_0, Core_1` | 7.28 | `8×8` (Yes) | 3.493 | Yes |
| `Style_4/fp_004` | 24 | 8 | 2 / 6 | 16 | `14.0 × 14.0` | 196.0 | 0.2857 | `Core_0, Core_1` | 6.08 | `8×8` (Yes) | 3.446 | Yes |
| `Style_4/fp_005` | 22 | 8 | 2 / 6 | 14 | `14.0 × 14.0` | 196.0 | 0.2857 | `Core_0, Core_1` | 8.54 | `8×8` (Yes) | 3.361 | Yes |
| `Style_4/fp_006` | 24 | 8 | 2 / 6 | 16 | `14.0 × 14.0` | 196.0 | 0.2857 | `Core_0, Core_1` | 7.62 | `8×8` (Yes) | 3.564 | Yes |
| **`Style_4/fp_007`** | **18** | **8** | **2 / 6** | **10** | **`14.0 × 14.0`** | **196.0** | **0.2857** | **`Core_0, Core_1`** | **11.66** | **`8×8` (Yes)** | **3.567** | **Yes** |
| `Style_4/fp_008` | 24 | 8 | 2 / 6 | 16 | `14.0 × 14.0` | 196.0 | 0.2857 | `Core_0, Core_1` | 9.22 | `8×8` (Yes) | 3.576 | Yes |
| `Style_4/fp_009` | 21 | 8 | 2 / 6 | 13 | `14.0 × 14.0` | 196.0 | 0.2857 | `Core_0, Core_1` | 7.07 | `8×8` (Yes) | 3.587 | Yes |
| `Style_4/fp_010` | 19 | 8 | 2 / 6 | 11 | `14.0 × 14.0` | 196.0 | 0.2857 | `Core_0, Core_1` | 7.00 | `8×8` (Yes) | 3.614 | Yes |

---

## 3. Recommended Three Pilot Floorplans (`Style_1/fp_001` Retained as Reference)

1. **`Style_2/fp_003`**
   - **Selection Rationale**: Tests **permuted Big-core IDs** (`Core_6_L0` and `Core_7_L0` are Big, `Core_0_L0..Core_5_L0` are Little), minimal passive blocks (**1 `FILL` block**, 9 total blocks), compact elongated die (`12.0 × 6.0 mm`, `72.0 mm²`, `2.0:1` aspect ratio, `77.78%` active silicon), and the **highest off-diagonal thermal coupling ratio** (`3.741`) in Stage A.
   - **Expected Thermal Behavior**: Higher lateral cross-heating between touching Big cores (`4.00 mm` apart, `R_big_big = 1.1853 K/W`) and adjacent Little cores on a dense die.

2. **`Style_3/fp_001`**
   - **Selection Rationale**: Tests **non-numeric `.flp` block ordering** (`Core_0_L0, Core_2_L0, Core_1_L0, Core_3_L0, ...`), tall narrow aspect ratio (`7.0 × 14.0 mm`, `98.0 mm²`, `0.50:1`), **`9` passive `FILL` blocks** (`17` total blocks), and separated Big cores (`8.00 mm` center distance).
   - **Expected Thermal Behavior**: Reduced direct Big-to-Big coupling (`R_big_big = 1.1096 K/W`) and stronger 1D vertical heat-spreading gradients along the `14 mm` axis.

3. **`Style_4/fp_007`**
   - **Selection Rationale**: Tests the **largest sparse square die** (`14.0 × 14.0 mm`, `196.0 mm²`, `28.57%` active silicon, **`10` passive `FILL` blocks**, `18` total blocks) and the **maximum Big-to-Big separation** in Stage A (`11.66 mm` center distance).
   - **Expected Thermal Behavior**: Lowest Big-to-Big coupling (`R_big_big = 1.0563 K/W`), lowest peak self-resistance (`r_diag_max = 2.3848 K/W` vs. `2.6520 K/W` in `Style_2/fp_003`), and greater lateral heat spreading into passive silicon whitespace.
