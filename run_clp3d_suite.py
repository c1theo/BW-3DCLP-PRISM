"""Run Part A (2,800 equal-time 1T 4-arm ablation runs across ALL 700 official OR-Library
BR1..BR7 3D Container Loading benchmarks) and Part B (deep multi-island push across ALL 700
benchmarks with independent zero-shared-code exact integer 3D + 100% full base-support
certificate verification on every single instance).

ZERO hardcoded local paths: uses pathlib.Path(__file__).resolve().parent.
"""
from __future__ import annotations

import concurrent.futures
import hashlib
import json
import os
import pathlib
import re
import statistics
import subprocess
import time
from typing import Any

from scipy.stats import wilcoxon

from verify_clp3d import verify_file

ROOT = pathlib.Path(__file__).resolve().parent
DATA_DIR = ROOT / "official_data"
MANIFEST_PATH = DATA_DIR / "manifest_clp3d_700_sha256.json"
RES_DIR = ROOT / "results"
CERTS_DIR = RES_DIR / "certs"
EXE = ROOT / ("bw_clp3d_prism.exe" if os.name == "nt" else "bw_clp3d_prism")

RESULT_RE = re.compile(
    r"RESULT mode=(\S+) packed_vol=(\d+) cont_vol=(\d+) vol_ub=(\d+) "
    r"util_pct=([0-9.]+) ub_pct=([0-9.]+) blind_opt=(\d+) n_boxes=(\d+) "
    r"nodes=(\d+) blocks=(\d+) elapsed=([0-9.]+)"
)


def run_solver(
    blind_path: pathlib.Path,
    mode: str,
    time_sec: float,
    threads: int,
    seed: int = 42,
    cert_path: pathlib.Path | None = None,
) -> dict[str, Any]:
    cmd = [
        str(EXE),
        "--input", str(blind_path),
        "--mode", mode,
        "--time", f"{time_sec:.4f}",
        "--threads", str(threads),
        "--seed", str(seed),
    ]
    if cert_path is not None:
        cmd += ["--cert", str(cert_path)]
    p = subprocess.run(cmd, capture_output=True, text=True, check=True)
    m = RESULT_RE.search(p.stdout)
    if not m:
        raise RuntimeError(f"Unparseable solver output for {blind_path.name} ({mode}): {p.stdout!r} {p.stderr!r}")
    return {
        "mode": m.group(1),
        "packed_vol": int(m.group(2)),
        "cont_vol": int(m.group(3)),
        "vol_ub": int(m.group(4)),
        "util_pct": float(m.group(5)),
        "ub_pct": float(m.group(6)),
        "blind_opt": int(m.group(7)),
        "n_boxes": int(m.group(8)),
        "nodes": int(m.group(9)),
        "blocks": int(m.group(10)),
        "elapsed": float(m.group(11)),
    }


def _part_a_worker(args: tuple[dict[str, Any], float]) -> dict[str, Any]:
    inst, budget = args
    blind_path = ROOT / inst["blind_file"]
    row: dict[str, Any] = {
        "name": inst["name"],
        "br_class": inst["br_class"],
        "container_vol": inst["container_vol"],
        "vol_ub_pct": inst["vol_ub_pct"],
        "arms": {},
    }
    arm_specs = [
        ("SingleBox_DBL_Greedy", "dbl"),
        ("SimpleBlock_VCS_Greedy", "simple"),
        ("GeneralBlock_MultiStart_Abl", "multistart"),
        ("BW_3DCLP_PRISM", "prism"),
    ]
    for arm_name, mode in arm_specs:
        r = run_solver(blind_path, mode, budget, threads=1, seed=42)
        row["arms"][arm_name] = {
            "packed_vol": r["packed_vol"],
            "util_pct": r["util_pct"],
            "n_boxes": r["n_boxes"],
            "nodes": r["nodes"],
            "blocks": r["blocks"],
            "elapsed": r["elapsed"],
        }
    return row


def run_part_a(instances: list[dict[str, Any]], budget_1t: float = 0.08, workers: int = 12) -> dict[str, Any]:
    print(f"=== PART A: Equal-Time 1T 4-Arm Ablation ({len(instances)} x 4 = {len(instances)*4} runs, t={budget_1t}s, workers={workers}) ===")
    t0 = time.time()
    rows: list[dict[str, Any]] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        for i, row in enumerate(ex.map(_part_a_worker, [(inst, budget_1t) for inst in instances]), 1):
            rows.append(row)
            if i % 100 == 0 or i == len(instances):
                p_mean = statistics.mean(r["arms"]["BW_3DCLP_PRISM"]["util_pct"] for r in rows)
                d_mean = statistics.mean(r["arms"]["SingleBox_DBL_Greedy"]["util_pct"] for r in rows)
                print(f"  Part A progress: {i}/{len(instances)} | PRISM={p_mean:.2f}% vs DBL={d_mean:.2f}% ({time.time()-t0:.1f}s)")
    elapsed = time.time() - t0

    arm_names = ["SingleBox_DBL_Greedy", "SimpleBlock_VCS_Greedy", "GeneralBlock_MultiStart_Abl", "BW_3DCLP_PRISM"]
    arm_summaries: dict[str, Any] = {}
    for a in arm_names:
        vals = [r["arms"][a]["util_pct"] for r in rows]
        by_br = {}
        for br in range(1, 8):
            bv = [r["arms"][a]["util_pct"] for r in rows if r["br_class"] == br]
            by_br[f"BR{br}"] = statistics.mean(bv)
        arm_summaries[a] = {
            "n_instances": len(vals),
            "mean_util_pct": statistics.mean(vals),
            "median_util_pct": statistics.median(vals),
            "min_util_pct": min(vals),
            "max_util_pct": max(vals),
            "ge_90_count": sum(1 for v in vals if v >= 90.0),
            "ge_92_count": sum(1 for v in vals if v >= 92.0),
            "by_class_mean_util_pct": by_br,
        }

    wilcoxon_vs_prism: dict[str, Any] = {}
    prism_vals = [r["arms"]["BW_3DCLP_PRISM"]["util_pct"] for r in rows]
    for base in arm_names[:-1]:
        base_vals = [r["arms"][base]["util_pct"] for r in rows]
        diffs = [p - b for p, b in zip(prism_vals, base_vals)]
        wins = sum(1 for d in diffs if d > 1e-12)
        ties = sum(1 for d in diffs if abs(d) <= 1e-12)
        losses = sum(1 for d in diffs if d < -1e-12)
        stat, pval = wilcoxon(diffs, alternative="greater", zero_method="wilcox")
        wilcoxon_vs_prism[base] = {
            "n_pairs": len(diffs),
            "wins": wins,
            "ties": ties,
            "losses": losses,
            "mean_util_gain_pp": statistics.mean(diffs),
            "wilcoxon_stat": float(stat),
            "wilcoxon_p_onesided": float(pval),
        }

    out = {
        "n_instances": len(instances),
        "n_arms": 4,
        "budget_sec_1t": budget_1t,
        "total_runs": len(instances) * 4,
        "elapsed_sec": elapsed,
        "arm_summaries": arm_summaries,
        "wilcoxon_vs_prism": wilcoxon_vs_prism,
        "per_instance": rows,
    }
    (RES_DIR / "clp3d_ablation_2800.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"PART A DONE in {elapsed:.1f}s:")
    for a in arm_names:
        s = arm_summaries[a]
        print(f"  {a:30s}: mean={s['mean_util_pct']:.4f}% med={s['median_util_pct']:.4f}% (>=92%: {s['ge_92_count']}/700)")
    for k, w in wilcoxon_vs_prism.items():
        print(f"  PRISM vs {k:28s}: {w['wins']}W-{w['ties']}T-{w['losses']}L gain=+{w['mean_util_gain_pp']:.4f}pp p={w['wilcoxon_p_onesided']:.3e}")
    return out


def _part_b_worker(args: tuple[dict[str, Any], float, int]) -> dict[str, Any]:
    inst, budget, threads = args
    blind_path = ROOT / inst["blind_file"]
    cert_path = CERTS_DIR / f"{inst['name']}.clp3d.json"
    r = run_solver(blind_path, "prism", budget, threads=threads, seed=42, cert_path=cert_path)
    v = verify_file(blind_path, cert_path, require_full_support=True)
    assert v["packed_vol"] == r["packed_vol"], f"Volume drift on {inst['name']}"
    assert v["n_boxes"] == r["n_boxes"], f"Box count drift on {inst['name']}"
    cert_sha = hashlib.sha256(cert_path.read_bytes()).hexdigest()
    return {
        "name": inst["name"],
        "br_class": inst["br_class"],
        "n_types": inst["n_types"],
        "total_boxes_avail": inst["total_boxes"],
        "container_vol": inst["container_vol"],
        "vol_ub": min(inst["container_vol"], inst["total_box_vol"]),
        "vol_ub_pct": inst["vol_ub_pct"],
        "packed_vol": r["packed_vol"],
        "util_pct": v["util_pct"],
        "gap_to_ub_pct": inst["vol_ub_pct"] - v["util_pct"],
        "blind_opt": r["blind_opt"],
        "n_boxes_packed": v["n_boxes"],
        "pair_checks": v["pair_checks"],
        "support_checks": v["support_checks"],
        "nodes": r["nodes"],
        "blocks": r["blocks"],
        "elapsed": r["elapsed"],
        "cert_file": f"results/certs/{inst['name']}.clp3d.json",
        "cert_sha256": cert_sha,
    }


def run_part_b(instances: list[dict[str, Any]], budget_sec: float = 0.60, threads_per_inst: int = 4, workers: int = 4) -> dict[str, Any]:
    CERTS_DIR.mkdir(parents=True, exist_ok=True)
    print(f"=== PART B: Deep Multi-Island Push Across ALL {len(instances)} BR1..BR7 Benchmarks (t={budget_sec}s, {threads_per_inst}T x {workers} workers) ===")
    t0 = time.time()
    rows: list[dict[str, Any]] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        for i, row in enumerate(ex.map(_part_b_worker, [(inst, budget_sec, threads_per_inst) for inst in instances]), 1):
            rows.append(row)
            if i % 100 == 0 or i == len(instances):
                u_mean = statistics.mean(r["util_pct"] for r in rows)
                print(f"  Part B progress: {i}/{len(instances)} | Mean Util={u_mean:.4f}% ({time.time()-t0:.1f}s)")
    elapsed = time.time() - t0

    # Combined SHA-256 over all 700 certificates in sorted canonical name order
    h_all = hashlib.sha256()
    for r in sorted(rows, key=lambda x: x["name"]):
        h_all.update(f"{r['name']}:{r['cert_sha256']}\n".encode("utf-8"))
    combined_sha = h_all.hexdigest()

    by_class: dict[str, Any] = {}
    for br in range(1, 8):
        sub = [r for r in rows if r["br_class"] == br]
        utils = [r["util_pct"] for r in sub]
        by_class[f"BR{br}"] = {
            "n_instances": len(sub),
            "n_types": sub[0]["n_types"],
            "mean_util_pct": statistics.mean(utils),
            "median_util_pct": statistics.median(utils),
            "min_util_pct": min(utils),
            "max_util_pct": max(utils),
            "mean_vol_ub_pct": statistics.mean(r["vol_ub_pct"] for r in sub),
            "mean_gap_to_ub_pct": statistics.mean(r["gap_to_ub_pct"] for r in sub),
            "ge_92_count": sum(1 for u in utils if u >= 92.0),
            "ge_94_count": sum(1 for u in utils if u >= 94.0),
            "blind_opt_count": sum(r["blind_opt"] for r in sub),
            "total_boxes_packed": sum(r["n_boxes_packed"] for r in sub),
            "mean_elapsed_sec": statistics.mean(r["elapsed"] for r in sub),
        }

    all_utils = [r["util_pct"] for r in rows]
    overall = {
        "n_instances": len(rows),
        "mean_util_pct": statistics.mean(all_utils),
        "median_util_pct": statistics.median(all_utils),
        "min_util_pct": min(all_utils),
        "max_util_pct": max(all_utils),
        "mean_vol_ub_pct": statistics.mean(r["vol_ub_pct"] for r in rows),
        "mean_gap_to_ub_pct": statistics.mean(r["gap_to_ub_pct"] for r in rows),
        "ge_90_count": sum(1 for u in all_utils if u >= 90.0),
        "ge_92_count": sum(1 for u in all_utils if u >= 92.0),
        "ge_94_count": sum(1 for u in all_utils if u >= 94.0),
        "blind_opt_count": sum(r["blind_opt"] for r in rows),
        "total_boxes_verified": sum(r["n_boxes_packed"] for r in rows),
        "total_pair_checks_verified": sum(r["pair_checks"] for r in rows),
        "total_support_checks_verified": sum(r["support_checks"] for r in rows),
        "total_beam_nodes_evaluated": sum(r["nodes"] for r in rows),
        "max_vol_drift": 0,
        "combined_700_certs_sha256": combined_sha,
        "total_elapsed_sec": elapsed,
        "budget_per_inst_sec": budget_sec,
        "threads_per_inst": threads_per_inst,
    }

    out = {
        "overall": overall,
        "by_class": by_class,
        "per_instance": rows,
    }
    (RES_DIR / "clp3d_push_all_700.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"PART B DONE in {elapsed:.1f}s | ALL 700 MEAN UTIL = {overall['mean_util_pct']:.4f}% (Med {overall['median_util_pct']:.4f}%, >=92%: {overall['ge_92_count']}/700, >=94%: {overall['ge_94_count']}/700)")
    for br in range(1, 8):
        c = by_class[f"BR{br}"]
        print(f"  BR{br} (m={c['n_types']:2d}): mean={c['mean_util_pct']:.4f}% med={c['median_util_pct']:.4f}% min={c['min_util_pct']:.2f}% max={c['max_util_pct']:.2f}% (>=94%: {c['ge_94_count']}/100)")
    return out


def main() -> None:
    RES_DIR.mkdir(parents=True, exist_ok=True)
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    instances = manifest["instances"]
    assert len(instances) == 700
    run_part_a(instances, budget_1t=0.12, workers=12)
    run_part_b(instances, budget_sec=0.75, threads_per_inst=4, workers=4)


if __name__ == "__main__":
    main()
