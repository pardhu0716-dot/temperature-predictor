# Stage C — Step 8, Checkpoint 1: Full 23-Floorplan Expansion Plan & Readiness Audit

## 1. Executive Summary

- **Total Original Stage A 2D Floorplans**: `23` (`Style_1`: 3, `Style_2`: 5, `Style_3`: 5, `Style_4`: 10)
- **Already Validated (`4` Floorplans — Preserved Read-Only)**:
  1. `Style_1/fp_001` (Original Stage C pilot: `C-01A/B/C/D`)
  2. `Style_2/fp_003` (Step 7 multi-floorplan pilot)
  3. `Style_3/fp_001` (Step 7 multi-floorplan pilot)
  4. `Style_4/fp_007` (Step 7 multi-floorplan pilot)
- **Remaining Floorplans to Expand (`19` Floorplans)**: **19/19 verified `READY` (`0` blockers)** via read-only `load_floorplan_spec` audit (`readiness_check.py` / `remaining_19_readiness.csv`).
- **Required New HotSpot Simulations**: `19 × 3 = 57` isolated 200-step (`2.00 s`, $\Delta t = 0.01\text{ s}$) $64\times64$ grid simulations.
- **Estimated Total Simulation Runtime (Sequential, AC Power)**: **`6.6–9.0 hours`** expected (`3.3–5.7 hours` optimistic; `14.3–23.8 hours` if battery-throttled). Execution is structured into **6 resumable batches of 3–4 floorplans** (`~1–1.5 hours` per batch on AC).
- **Zero Simulations Run / Zero Files Modified Outside `full_floorplan_expansion/`**: Strictly planning and readiness verification only.

---

## 2. Readiness Audit of the 19 Remaining Floorplans

Every remaining floorplan was verified programmatically against `generalized_models/floorplan_metadata.py` (`load_floorplan_spec`): positive block dimensions, zero block overlaps, die boundary containment matching `_tim.flp`, valid `.lcf` and `hotspot.config`, geometry-based Big/Little classification, and exact $8\times8$ Stage A $R$-matrix row/column alignment.

| # | Floorplan | Active ($N$) | Passive `FILL` | Total Blocks | Die W × H (mm) | Die Area ($\text{mm}^2$) | Big Core IDs | Numeric `.flp` Order | Stage A $R$ Shape & Match | Status |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :--- | :---: | :---: | :---: |
| 1 | `Style_1/fp_002` | 8 | 3 | 11 | `9 × 11` | `99` | `Core_0, Core_1` | Yes | `8×8` (Exact) | **READY** |
| 2 | `Style_1/fp_003` | 8 | 3 | 11 | `16 × 8` | `128` | `Core_0, Core_1` | Yes | `8×8` (Exact) | **READY** |
| 3 | `Style_2/fp_001` | 8 | 2 | 10 | `10 × 8` | `80` | `Core_3, Core_7` | Yes | `8×8` (Exact) | **READY** |
| 4 | `Style_2/fp_002` | 8 | 4 | 12 | `9 × 10` | `90` | `Core_3, Core_5` | Yes | `8×8` (Exact) | **READY** |
| 5 | `Style_2/fp_004` | 8 | 1 | 9 | `10 × 6` | `60` | `Core_0, Core_1` | Yes | `8×8` (Exact) | **READY** |
| 6 | `Style_2/fp_005` | 8 | 1 | 9 | `10 × 6` | `60` | `Core_6, Core_7` | Yes | `8×8` (Exact) | **READY** |
| 7 | `Style_3/fp_002` | 8 | 12 | 20 | `13 × 12` | `156` | `Core_0, Core_1` | **No** | `8×8` (Exact) | **READY** |
| 8 | `Style_3/fp_003` | 8 | 3 | 11 | `14 × 6` | `84` | `Core_0, Core_1` | **No** | `8×8` (Exact) | **READY** |
| 9 | `Style_3/fp_004` | 8 | 3 | 11 | `6 × 14` | `84` | `Core_0, Core_1` | **No** | `8×8` (Exact) | **READY** |
| 10 | `Style_3/fp_005` | 8 | 3 | 11 | `14 × 6` | `84` | `Core_0, Core_1` | **No** | `8×8` (Exact) | **READY** |
| 11 | `Style_4/fp_001` | 8 | 17 | 25 | `14 × 14` | `196` | `Core_0, Core_1` | Yes | `8×8` (Exact) | **READY** |
| 12 | `Style_4/fp_002` | 8 | 12 | 20 | `14 × 14` | `196` | `Core_0, Core_1` | Yes | `8×8` (Exact) | **READY** |
| 13 | `Style_4/fp_003` | 8 | 16 | 24 | `14 × 14` | `196` | `Core_0, Core_1` | Yes | `8×8` (Exact) | **READY** |
| 14 | `Style_4/fp_004` | 8 | 16 | 24 | `14 × 14` | `196` | `Core_0, Core_1` | Yes | `8×8` (Exact) | **READY** |
| 15 | `Style_4/fp_005` | 8 | 14 | 22 | `14 × 14` | `196` | `Core_0, Core_1` | Yes | `8×8` (Exact) | **READY** |
| 16 | `Style_4/fp_006` | 8 | 16 | 24 | `14 × 14` | `196` | `Core_0, Core_1` | Yes | `8×8` (Exact) | **READY** |
| 17 | `Style_4/fp_008` | 8 | 16 | 24 | `14 × 14` | `196` | `Core_0, Core_1` | Yes | `8×8` (Exact) | **READY** |
| 18 | `Style_4/fp_009` | 8 | 13 | 21 | `14 × 14` | `196` | `Core_0, Core_1` | Yes | `8×8` (Exact) | **READY** |
| 19 | `Style_4/fp_010` | 8 | 11 | 19 | `14 × 14` | `196` | `Core_0, Core_1` | Yes | `8×8` (Exact) | **READY** |

**Blockers Identified**: **`0` data or geometry blockers.** All 19 floorplans have valid HotSpot inputs, non-overlapping geometries, and exact $8\times8$ Stage A $R$ matrices.

---

## 3. Reusability of Step 7 Generalized Models & Required Batch Code

### Directly Reusable Without Modification
The three core modules under `stage_c/transient/multi_floorplan_pilot/generalized_models/` can be imported read-only with **zero modifications**:
1. `floorplan_metadata.py` — already handles arbitrary $N$, variable passive `FILL` counts (`1..17`), permuted Big-core IDs (`Style_2`), and non-numeric `.flp` ordering (`Style_3`).
2. `transient_models.py` — `GeneralizedOneSpeedModel` and `GeneralizedTwoSpeedModel` already match the original Stage C 8-core equations to `0.000e+00 °C`.
3. `calibration.py` — already includes the Step 7 convergence-audit fix prioritizing `res.success == True` in deterministic multi-start `L-BFGS-B`.

### New Batch-Orchestration Scripts to Create Under `stage_c/transient/full_floorplan_expansion/`
Only lightweight orchestration wrappers are needed inside `full_floorplan_expansion/` (without touching `multi_floorplan_pilot/`):
1. `scripts/generate_batch_workloads.py` — generates deterministic Workloads A, B, and C for a requested batch using a fixed registry of 19 unique Workload C seeds (`20261201` through `20261219`), skipping any already-generated `.ptrace` matching its manifest SHA-256.
2. `scripts/run_batch_hotspot.py` — sequential, one-process-at-a-time HotSpot runner with `--batch <id>` selector, automatic skip of verified `*.completed.json` runs, automatic preservation of interrupted partial `.ttrace` files, and atomic `.tmp` $\to$ `os.replace()` completion markers.
3. `scripts/calibrate_batch.py` — strictly isolated A+B joint calibration per floorplan, asserting `status == 0` and `success == True` for every core, saving frozen parameter JSONs with SHA-256 hashes (never importing or touching Workload C).
4. `scripts/evaluate_batch_unseen.py` — target-isolated frozen evaluation on Workload C, verifying parameter SHA-256 before and after, benchmarking inference latency, and saving predictions and metrics.
5. `scripts/consolidate_all_23.py` — read-only consolidation of all 23 floorplans (`4` prior + `19` new) once all batches complete.

---

## 4. HotSpot Simulation Count & Runtime Estimation

- **Total Simulations Needed**: `19 floorplans × 3 workloads (A, B, C) = 57 HotSpot 6.0 grid runs`.
- **Empirical Runtime Reference from Prior Measured Runs on This Machine**:
  - Fast AC runs (`Style_4/fp_007`): `210–214 s` (`~3.5 min/run`).
  - Typical AC runs (`Style_1/fp_001` C-01A..D; `Style_3/fp_001` B & C): `456–579 s` (`~7.6–9.7 min/run`).
  - Battery-throttled runs (overnight Step 7 `Style_2/fp_003` & `Style_3/fp_001` A): `1399–1887 s` (`~23–31 min/run`).

| Operating Regime | Per-Run Estimate | Per-Floorplan (3 runs) | 3-Floorplan Batch (9 runs) | Full 19-Floorplan Total (57 runs) |
| :--- | :---: | :---: | :---: | :---: |
| **Optimistic (Fast AC)** | `3.5–6.0 min` | `10.5–18.0 min` | `32–54 min` | **`3.3–5.7 hours`** |
| **Expected (Typical AC)** | `7.0–9.5 min` | `21.0–28.5 min` | `1.0–1.4 hours` | **`6.6–9.0 hours`** |
| **Conservative (Throttled / Battery)** | `15.0–25.0 min` | `45.0–75.0 min` | `2.3–3.8 hours` | **`14.3–23.8 hours`** |

- **Calibration & Evaluation Runtime**: `~1.5–2.0 s` per floorplan for joint A+B calibration + `< 1 s` for frozen Workload C validation (`< 1 minute` total across all 19 floorplans).
- **Operational Recommendation**: Keep the laptop plugged into AC power during batch execution to avoid the $3\times$ battery-throttling slowdown observed in Step 7.

---

## 5. Proposed Batch Order (Initial Batch of 3 + Remaining 16)

### Initial Pilot Batch — Batch 1 (`3` Representative Floorplans, `9` Simulations)
Selected to immediately stress-test the remaining geometric extremes not yet covered by Step 7:
1. **`Style_2/fp_005`** (`10×6 mm = 60 mm²`, `93.33%` active silicon, `1` FILL, permuted Big cores `Core_6, Core_7`): **Smallest die area / highest active density** in the entire Stage A dataset.
2. **`Style_3/fp_002`** (`13×12 mm = 156 mm²`, `12` FILL, **non-numeric `.flp` ordering**): **Lowest off-diagonal coupling ratio** (`3.354`) in Stage A and large asymmetric multi-FILL layout.
3. **`Style_4/fp_001`** (`14×14 mm = 196 mm²`, **`17` passive FILL blocks**, `25` total blocks): **Maximum total block count** in Stage A with wide Big-core separation (`10.44 mm`).

### Subsequent Planned Batches (Batches 2–6, `16` Floorplans, `48` Simulations)
- **Batch 2 (`3` floorplans)**: `Style_1/fp_002`, `Style_1/fp_003`, `Style_2/fp_001` (`Core_3, Core_7` Big)
- **Batch 3 (`3` floorplans)**: `Style_2/fp_002` (`Core_3, Core_5` Big), `Style_2/fp_004` (`60 mm²`), `Style_3/fp_003` (`14×6 mm`, non-numeric)
- **Batch 4 (`3` floorplans)**: `Style_3/fp_004` (`6×14 mm`, non-numeric), `Style_3/fp_005` (`14×6 mm`, non-numeric), `Style_4/fp_002`
- **Batch 5 (`3` floorplans)**: `Style_4/fp_003`, `Style_4/fp_004`, `Style_4/fp_005`
- **Batch 6 (`4` floorplans)**: `Style_4/fp_006`, `Style_4/fp_008`, `Style_4/fp_009`, `Style_4/fp_010`

---

## 6. Automated Workflow, Checkpointing, Recovery & Data Split

1. **Strict Calibration / Validation Split**:
   - **Training**: Workloads **A** (constant `20/8 W`, `200` steps) + **B** (4-phase synchronous `10/5 → 20/10 → 10/5 → 15/8 W`, `200` steps) using joint A+B `L-BFGS-B` calibration.
   - **Unseen Evaluation**: Workload **C** (independent seeded asynchronous switching, `200` steps) is structurally verified after HotSpot finishes, **never** read by `calibrate_batch.py`, and evaluated strictly by `evaluate_batch_unseen.py` after parameter SHA-256 freezing.
2. **Shutdown-Resilient Recovery Design**:
   - Every HotSpot run executes sequentially in its own isolated directory `simulations/<tag>/workload_<a|b|c>/`.
   - Before launching HotSpot, the runner checks for a verified completion record (log `EXIT_CODE: 0` + `"Simulation complete."` + non-empty `.steady` + 200-row Kelvin `.ttrace` + matching `.ptrace` SHA-256) and skips completed runs automatically.
   - Any truncated `.ttrace` from an unexpected shutdown is moved to `*_interrupted_partial.ttrace` before rerunning.
   - Every JSON manifest, completion marker, and frozen parameter file is written atomically via `.tmp` + `os.replace()`.
   - Parameter SHA-256 hashes are verified both before and after Workload C evaluation.

---

## 7. Final 23-Floorplan Consolidation Design

Once all 6 batches complete, `consolidate_all_23.py` will assemble (without modifying any prior Stage C pilot files):
- `consolidated/all_23_floorplans_summary.csv` — one row per floorplan (`23` rows) with geometry metadata, provenance tag (`original_pilot`, `step7_pilot`, `step8_batch_1..6`), training A+B RMSE, unseen RMSE/MAE/MaxErr, improvement factor, latency, model size, and frozen parameter SHA-256.
- `consolidated/all_23_per_core_parameters.csv` — all `23 × 8 = 184` core instances with physical coordinates, core type, Big/Little neighbor distances, fitted $(\beta_i, \tau_{\text{fast},i}, \tau_{\text{slow},i})$, and per-core unseen errors (ready for future Stage B + Stage C geometry-to-transient ML integration).
- Per-style (`Style_1..4`) and equal-weight 23-floorplan aggregate summaries with distribution statistics (median, IQR, min, max, worst-case floorplan).
