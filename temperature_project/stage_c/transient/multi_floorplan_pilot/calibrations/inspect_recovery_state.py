#!/usr/bin/env python3
"""Inspect and classify the recovery status of all 9 Checkpoint 3 HotSpot simulations."""

import hashlib
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path("/home/pardhu/temperature_project")
DATASET_2D_DIR = PROJECT_ROOT / "dataset/Sample_dataset/2D_floorplans"
PILOT_ROOT = PROJECT_ROOT / "stage_c/transient/multi_floorplan_pilot"
SIMULATIONS_ROOT = PILOT_ROOT / "simulations"

sys.path.insert(0, str(PILOT_ROOT / "generalized_models"))

from floorplan_metadata import load_floorplan_spec, parse_ptrace_for_spec, parse_ttrace_celsius_for_spec
from workload_generator import FLOORPLAN_TAGS, NUM_STEPS


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    for full_name, tag in FLOORPLAN_TAGS.items():
        spec = load_floorplan_spec(DATASET_2D_DIR / full_name, full_name)
        sim_base = SIMULATIONS_ROOT / tag
        manifest = json.loads((sim_base / f"{tag}_workloads_manifest.json").read_text(encoding="utf-8"))

        workloads = [
            ("A_constant", "workload_a_constant", f"{tag}_a_constant", manifest["workload_a"]["sha256"]),
            ("B_dynamic", "workload_b_dynamic", f"{tag}_b_dynamic", manifest["workload_b"]["sha256"]),
            ("C_validation", "workload_c_validation", f"{tag}_c_validation", manifest["workload_c"]["sha256"]),
        ]

        for w_label, sub, base, expected_p_sha in workloads:
            rdir = sim_base / sub
            pt = rdir / f"{base}.ptrace"
            tt = rdir / f"{base}.ttrace"
            lg = rdir / f"{base}_hotspot.log"
            st = rdir / f"{base}_time_averaged.steady"

            if not tt.exists() and not lg.exists() and not st.exists():
                print(f"{full_name:<15} | {w_label:<12} | NOT STARTED")
                continue

            lines = [l for l in tt.read_text(encoding="utf-8").splitlines() if l.strip()] if tt.exists() else []
            log_ok = False
            runtime = None
            if lg.exists():
                ltxt = lg.read_text(encoding="utf-8")
                log_ok = ("EXIT_CODE: 0" in ltxt) and ("Simulation complete." in ltxt)
                for ln in ltxt.splitlines():
                    if ln.startswith("RUNTIME_S:"):
                        runtime = float(ln.split(":", 1)[1].strip())

            p_ok = pt.exists() and (sha256_file(pt) == expected_p_sha)

            if log_ok and st.exists() and st.stat().st_size > 0 and p_ok and len(lines) == NUM_STEPS + 1:
                try:
                    parse_ptrace_for_spec(pt, spec, expected_steps=NUM_STEPS)
                    tk, tc = parse_ttrace_celsius_for_spec(tt, spec, expected_steps=NUM_STEPS)
                    t_sha = sha256_file(tt)
                    print(
                        f"{full_name:<15} | {w_label:<12} | COMPLETE AND VERIFIED | "
                        f"rows={len(lines)-1} | runtime={runtime:.2f}s | "
                        f"T=[{tc.min():.2f}, {tc.max():.2f}]°C | ttrace_sha={t_sha}"
                    )
                except Exception as exc:
                    print(f"{full_name:<15} | {w_label:<12} | INCOMPLETE OR CORRUPTED ({exc})")
            else:
                print(
                    f"{full_name:<15} | {w_label:<12} | INCOMPLETE OR CORRUPTED | "
                    f"ttrace_lines={len(lines)} | log_ok={log_ok} | steady_exists={st.exists()}"
                )


if __name__ == "__main__":
    main()
