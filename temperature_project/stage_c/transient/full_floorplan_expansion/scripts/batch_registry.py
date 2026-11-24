#!/usr/bin/env python3
"""
Deterministic Batch & Seed Registry for Full 23-Floorplan Expansion (Stage C Step 8).
"""

from typing import Dict, List, Tuple

# Deterministic Workload C seeds for all 19 remaining floorplans (never reused across floorplans)
EXPANSION_BATCHES: Dict[str, List[Tuple[str, str, int]]] = {
    "batch1": [
        ("Style_2/fp_005", "style2_fp005", 20261201),
        ("Style_3/fp_002", "style3_fp002", 20261202),
        ("Style_4/fp_001", "style4_fp001", 20261203),
    ],
    "batch2": [
        ("Style_1/fp_002", "style1_fp002", 20261204),
        ("Style_1/fp_003", "style1_fp003", 20261205),
        ("Style_2/fp_001", "style2_fp001", 20261206),
    ],
    "batch3": [
        ("Style_2/fp_002", "style2_fp002", 20261207),
        ("Style_2/fp_004", "style2_fp004", 20261208),
        ("Style_3/fp_003", "style3_fp003", 20261209),
    ],
    "batch4": [
        ("Style_3/fp_004", "style3_fp004", 20261210),
        ("Style_3/fp_005", "style3_fp005", 20261211),
        ("Style_4/fp_002", "style4_fp002", 20261212),
    ],
    "batch5": [
        ("Style_4/fp_003", "style4_fp003", 20261213),
        ("Style_4/fp_004", "style4_fp004", 20261214),
        ("Style_4/fp_005", "style4_fp005", 20261215),
    ],
    "batch6": [
        ("Style_4/fp_006", "style4_fp006", 20261216),
        ("Style_4/fp_008", "style4_fp008", 20261217),
        ("Style_4/fp_009", "style4_fp009", 20261218),
        ("Style_4/fp_010", "style4_fp010", 20261219),
    ],
}
