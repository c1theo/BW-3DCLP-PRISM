"""Hostile OP-16 zero-trust pytest verification suite for BW-3DCLP-PRISM across ALL 700
official OR-Library Bischoff & Ratcliff (1995) BR1..BR7 3D Container Loading benchmarks.

Strictly generic hygiene regexes only. ZERO hardcoded local paths.
"""
from __future__ import annotations

import copy
import hashlib
import json
import os
import pathlib
import re
import statistics
import subprocess

import pytest
from scipy.stats import wilcoxon

from verify_clp3d import parse_blind_clp3d, verify_certificate, verify_file

ROOT = pathlib.Path(__file__).resolve().parent
DATA_DIR = ROOT / "official_data"
MANIFEST_PATH = DATA_DIR / "manifest_clp3d_700_sha256.json"
RES_DIR = ROOT / "results"
CERTS_DIR = RES_DIR / "certs"
CPP_SRC = ROOT / "bw_clp3d_prism.cpp"


def test_1_official_orlib_manifest_and_blindness() -> None:
    """Verify all 7 verbatim OR-Library thpack1..7 raw files and all 700 strictly blind .clp3d inputs."""
    assert MANIFEST_PATH.exists()
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    assert manifest["total_instances"] == 700
    assert len(manifest["raw_files"]) == 7
    assert len(manifest["instances"]) == 700

    for fname, meta in manifest["raw_files"].items():
        p = DATA_DIR / "raw" / fname
        assert p.exists(), f"Missing raw file {fname}"
        b = p.read_bytes()
        assert len(b) == meta["bytes"]
        assert hashlib.sha256(b).hexdigest() == meta["sha256"]

    class_counts = {br: 0 for br in range(1, 8)}
    for inst in manifest["instances"]:
        bp = ROOT / inst["blind_file"]
        assert bp.exists()
        raw = bp.read_bytes()
        assert hashlib.sha256(raw).hexdigest() == inst["blind_sha256"]
        txt = raw.decode("utf-8")
        # Strictly blind: only numeric container & box-type lines, zero solution/BKS metadata
        assert re.fullmatch(r"[0-9\s]+", txt), f"Non-numeric token in blind file {bp.name}"
        parsed = parse_blind_clp3d(bp)
        assert parsed["L"] == inst["L"] and parsed["W"] == inst["W"] and parsed["H"] == inst["H"]
        assert parsed["n_types"] == inst["n_types"]
        class_counts[inst["br_class"]] += 1

    for br in range(1, 8):
        assert class_counts[br] == 100


def test_2_live_strict_compile_and_builtin_selftest(tmp_path: pathlib.Path) -> None:
    """Recompile clean-room C++20/OpenMP solver from scratch under -Wall -Wextra -Werror and run --self-test."""
    out_bin = tmp_path / ("bw_clp3d_test" + (".exe" if os.name == "nt" else ""))
    cmd = [
        "g++", "-O3", "-march=native", "-fopenmp", "-std=c++20",
        "-Wall", "-Wextra", "-Werror",
        str(CPP_SRC), "-o", str(out_bin),
    ]
    c = subprocess.run(cmd, capture_output=True, text=True)
    assert c.returncode == 0, f"Compile failed:\n{c.stderr}"
    st = subprocess.run([str(out_bin), "--self-test"], capture_output=True, text=True)
    assert st.returncode == 0, f"--self-test failed:\n{st.stdout}\n{st.stderr}"
    assert "SELF_TEST PASS:" in st.stdout
    assert "support_violations=0 overlap_violations=0 max_drift=0" in st.stdout


def test_3_hostile_verifier_15_negative_controls(tmp_path: pathlib.Path) -> None:
    """Prove zero-shared-code verifier rejects all 15 hostile geometric & stability attacks."""
    # Construct clean tiny blind test instance: 10x10x10 container, 2 box types
    # Type 0: 5x5x5, fl=0 fw=0 fh=1 (only height=5 vertical!), qty=4
    # Type 1: 6x4x3, fl=0 fw=1 fh=1 (height 4 or 3 vertical, NOT 6!), qty=2
    blind = tmp_path / "tiny.clp3d"
    blind.write_text("10 10 10\n2\n5 0 5 0 5 1 4\n6 0 4 1 3 1 2\n", encoding="utf-8")

    # Valid base certificate: two Type-0 boxes at (0,0,0) and (5,0,0) forming 10x5x5 platform,
    # plus one Type-1 box (6x4x3) straddling BOTH at (2,0,5) -> 100% supported!
    valid_cert = {
        "L": 10, "W": 10, "H": 10,
        "container_vol": 1000,
        "packed_vol": 2 * 125 + 72,
        "n_boxes": 3,
        "placements": [
            [0, 0, 0, 0, 5, 5, 5],
            [0, 5, 0, 0, 5, 5, 5],
            [1, 2, 0, 5, 6, 4, 3],
        ],
    }
    ok = verify_certificate(blind, valid_cert, require_full_support=True)
    assert ok["packed_vol"] == 322 and ok["drift"] == 0 and ok["support_checks"] == 1

    def make_attack(mutator):
        c = copy.deepcopy(valid_cert)
        mutator(c)
        return c

    attacks = [
        # 1. 3D overlap by 1 unit in X
        make_attack(lambda c: c["placements"][1].__setitem__(1, 4)),
        # 2. Out of container bounds (+1 past L=10)
        make_attack(lambda c: c["placements"][1].__setitem__(1, 6)),
        # 3. Negative coordinate (-1 in Y)
        make_attack(lambda c: c["placements"][0].__setitem__(2, -1)),
        # 4. Forbidden vertical orientation (Type 1 has fl=0 so dz=6 is forbidden!)
        make_attack(lambda c: (
            c["placements"].__setitem__(2, [1, 0, 0, 0, 3, 4, 6]),
            c["placements"].__setitem__(0, [0, 5, 5, 0, 5, 5, 5]),
            c["placements"].__setitem__(1, [0, 0, 5, 0, 5, 5, 5]),
        )),
        # 5. Box type quantity exceeded (3 boxes of Type 1 when qty=2)
        make_attack(lambda c: (
            c["placements"].__setitem__(0, [1, 0, 0, 0, 6, 4, 3]),
            c["placements"].__setitem__(1, [1, 0, 4, 0, 6, 4, 3]),
            c["placements"].__setitem__(2, [1, 0, 0, 3, 6, 4, 3]),
            c.__setitem__("packed_vol", 216),
        )),
        # 6. Floating box at z=6 (1-unit air gap above z_top=5!)
        make_attack(lambda c: c["placements"][2].__setitem__(3, 6)),
        # 7. Partial base-support overhang by 1 unit in Y (y=2 -> [2,6] overhangs y=5 support!)
        make_attack(lambda c: c["placements"][2].__setitem__(2, 2)),
        # 8. Partial base-support overhang by 1 unit in X (box1 removed -> right half unsupported!)
        make_attack(lambda c: (c["placements"].pop(1), c.__setitem__("packed_vol", 197))),
        # 9. Claimed volume drift (+1 unit)
        make_attack(lambda c: c.__setitem__("packed_vol", 323)),
        # 10. Non-integer float coordinate
        make_attack(lambda c: c["placements"][0].__setitem__(1, 0.0)),
        # 11. Invalid box type index (t=2 when n_types=2)
        make_attack(lambda c: c["placements"][0].__setitem__(0, 2)),
        # 12. Zero dimension
        make_attack(lambda c: c["placements"][0].__setitem__(4, 0)),
        # 13. Duplicate identical placement (100% overlap)
        make_attack(lambda c: (c["placements"].append([0, 0, 0, 0, 5, 5, 5]), c.__setitem__("packed_vol", 447))),
        # 14. Missing 'placements' key
        make_attack(lambda c: c.pop("placements")),
        # 15. Non-integer claimed packed_vol (bool)
        make_attack(lambda c: c.__setitem__("packed_vol", True)),
    ]
    assert len(attacks) == 15
    for idx, atk in enumerate(attacks, 1):
        with pytest.raises(ValueError, match=r".+"):
            verify_certificate(blind, atk, require_full_support=True)


def test_4_independent_replay_all_700_certificates_and_ablation() -> None:
    """Independently replay ALL 700 persisted .clp3d.json certs and Part A 2,800-run Wilcoxon stats."""
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    part_a = json.loads((RES_DIR / "clp3d_ablation_2800.json").read_text(encoding="utf-8"))
    part_b = json.loads((RES_DIR / "clp3d_push_all_700.json").read_text(encoding="utf-8"))
    summary = json.loads((RES_DIR / "clp3d_prism_summary.json").read_text(encoding="utf-8"))

    # 1. Replay Part A 2,800-run Wilcoxon stats independently
    rows_a = part_a["per_instance"]
    assert len(rows_a) == 700
    prism_u = [r["arms"]["BW_3DCLP_PRISM"]["util_pct"] for r in rows_a]
    for base in ["SingleBox_DBL_Greedy", "SimpleBlock_VCS_Greedy", "GeneralBlock_MultiStart_Abl"]:
        base_u = [r["arms"][base]["util_pct"] for r in rows_a]
        diffs = [p - b for p, b in zip(prism_u, base_u)]
        stat, pval = wilcoxon(diffs, alternative="greater", zero_method="wilcox")
        ref = part_a["wilcoxon_vs_prism"][base]
        assert abs(stat - ref["wilcoxon_stat"]) < 1e-6
        assert abs(pval - ref["wilcoxon_p_onesided"]) < 1e-12
        assert pval < 1e-20, f"Expected overwhelming significance vs {base}, got {pval}"

    # 2. Replay ALL 700 persisted Part B certificates with zero-shared-code verifier
    rows_b = part_b["per_instance"]
    assert len(rows_b) == 700
    by_name = {i["name"]: i for i in manifest["instances"]}
    h_all = hashlib.sha256()
    tot_boxes = 0
    tot_pairs = 0
    tot_supp = 0
    utils = []

    for r in sorted(rows_b, key=lambda x: x["name"]):
        inst = by_name[r["name"]]
        bp = ROOT / inst["blind_file"]
        cp = ROOT / r["cert_file"]
        assert cp.exists(), f"Missing cert {cp}"
        csha = hashlib.sha256(cp.read_bytes()).hexdigest()
        assert csha == r["cert_sha256"]
        h_all.update(f"{r['name']}:{csha}\n".encode("utf-8"))
        v = verify_file(bp, cp, require_full_support=True)
        assert v["packed_vol"] == r["packed_vol"]
        assert v["n_boxes"] == r["n_boxes_packed"]
        assert v["drift"] == 0
        assert abs(v["util_pct"] - r["util_pct"]) < 1e-9
        tot_boxes += v["n_boxes"]
        tot_pairs += v["pair_checks"]
        tot_supp += v["support_checks"]
        utils.append(v["util_pct"])

    ov = part_b["overall"]
    assert h_all.hexdigest() == ov["combined_700_certs_sha256"]
    assert tot_boxes == ov["total_boxes_verified"]
    assert tot_pairs == ov["total_pair_checks_verified"]
    assert tot_supp == ov["total_support_checks_verified"]
    assert abs(statistics.mean(utils) - ov["mean_util_pct"]) < 1e-9
    assert abs(ov["mean_util_pct"] - summary["part_b_push"]["overall"]["mean_util_pct"]) < 1e-9


def test_5_generic_hygiene_and_artifacts() -> None:
    """Check cleanroom text artifacts for zero em/en dashes, zero email/handle tokens, and zero hardcoded paths."""
    assert (RES_DIR / "clp3d_prism_dashboard.png").exists()
    assert (RES_DIR / "clp3d_prism_dashboard.png").stat().st_size > 100_000
    assert (ROOT / "BW_3DCLP_PRISM_PAPER.md").exists()

    text_files = [
        ROOT / "fetch_clp3d_orlib.py",
        ROOT / "verify_clp3d.py",
        ROOT / "bw_clp3d_prism.cpp",
        ROOT / "run_clp3d_suite.py",
        ROOT / "generate_clp3d_report_and_plots.py",
        ROOT / "BW_3DCLP_PRISM_PAPER.md",
        RES_DIR / "clp3d_prism_summary.json",
    ]
    abs_path_re = re.compile(r"(?:[A-Za-z]:\\|/Users/|/home/)")
    for fp in text_files:
        assert fp.exists(), f"Missing {fp.name}"
        txt = fp.read_text(encoding="utf-8")
        assert "\u2014" not in txt, f"Em dash found in {fp.name}"
        assert "\u2013" not in txt, f"En dash found in {fp.name}"
        assert "@" not in txt, f"At-sign found in {fp.name}"
        assert not abs_path_re.search(txt), f"Hardcoded absolute path found in {fp.name}"
