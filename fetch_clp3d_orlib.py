"""Download verbatim Official Brunel OR-Library Bischoff & Ratcliff (1995) 3D Container
Loading Problem (3D-CLP) benchmark files thpack1.txt..thpack7.txt (BR1..BR7, ALL 700
canonical benchmarks), parse into strictly blind canonical .clp3d inputs, and write
official_data/manifest_clp3d_700_sha256.json.

ZERO hardcoded local paths: uses pathlib.Path(__file__).resolve().parent.
"""
from __future__ import annotations

import hashlib
import json
import pathlib
import urllib.request

BASE_URL = "https://people.brunel.ac.uk/~mastjjb/jeb/orlib/files"
ROOT = pathlib.Path(__file__).resolve().parent
DATA_DIR = ROOT / "official_data"
RAW_DIR = DATA_DIR / "raw"
BLIND_DIR = DATA_DIR / "blind"


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def parse_thpack(text: str, br_class: int) -> list[dict]:
    tokens = text.split()
    pos = 0
    n_probs = int(tokens[pos]); pos += 1
    assert n_probs == 100, f"Expected 100 problems in BR{br_class}, got {n_probs}"
    out = []
    for p_idx in range(1, n_probs + 1):
        pid = int(tokens[pos]); seed = int(tokens[pos + 1]); pos += 2
        assert pid == p_idx, f"Problem index mismatch {pid} vs {p_idx}"
        L = int(tokens[pos]); W = int(tokens[pos + 1]); H = int(tokens[pos + 2]); pos += 3
        n_types = int(tokens[pos]); pos += 1
        box_types = []
        total_boxes = 0
        total_box_vol = 0
        for t_idx in range(1, n_types + 1):
            tid = int(tokens[pos])
            l = int(tokens[pos + 1]); fl = int(tokens[pos + 2])
            w = int(tokens[pos + 3]); fw = int(tokens[pos + 4])
            h = int(tokens[pos + 5]); fh = int(tokens[pos + 6])
            qty = int(tokens[pos + 7])
            pos += 8
            assert tid == t_idx
            assert fl in (0, 1) and fw in (0, 1) and fh in (0, 1)
            assert (fl + fw + fh) >= 1, f"Box type {tid} has no permissible vertical orientation"
            box_types.append([l, fl, w, fw, h, fh, qty])
            total_boxes += qty
            total_box_vol += l * w * h * qty
        cont_vol = L * W * H
        name = f"BR{br_class}_{p_idx:03d}"
        out.append({
            "name": name,
            "br_class": br_class,
            "problem_id": pid,
            "seed": seed,
            "L": L,
            "W": W,
            "H": H,
            "container_vol": cont_vol,
            "n_types": n_types,
            "total_boxes": total_boxes,
            "total_box_vol": total_box_vol,
            "vol_ub_pct": min(100.0, 100.0 * total_box_vol / cont_vol),
            "box_types": box_types,
        })
    assert pos == len(tokens), f"Unparsed trailing tokens in BR{br_class}: {pos}/{len(tokens)}"
    return out


def write_blind_clp3d(inst: dict, out_path: pathlib.Path) -> str:
    """Strictly blind input format: L W H, n_types, and n_types lines of (l fl w fw h fh qty)."""
    lines = [f"{inst['L']} {inst['W']} {inst['H']}", f"{inst['n_types']}"]
    for l, fl, w, fw, h, fh, qty in inst["box_types"]:
        lines.append(f"{l} {fl} {w} {fw} {h} {fh} {qty}")
    payload = ("\n".join(lines) + "\n").encode("utf-8")
    out_path.write_bytes(payload)
    return sha256_bytes(payload)


def main() -> None:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    BLIND_DIR.mkdir(parents=True, exist_ok=True)

    raw_files = {}
    instances = []
    class_stats = {}

    for br in range(1, 8):
        fname = f"thpack{br}.txt"
        raw_path = RAW_DIR / fname
        if not raw_path.exists():
            url = f"{BASE_URL}/{fname}"
            req = urllib.request.Request(url, headers={"User-Agent": "BW-3DCLP-PRISM/1.0"})
            with urllib.request.urlopen(req, timeout=30) as resp:
                raw_bytes = resp.read()
            raw_path.write_bytes(raw_bytes)
        else:
            raw_bytes = raw_path.read_bytes()

        raw_files[fname] = {
            "url": f"{BASE_URL}/{fname}",
            "bytes": len(raw_bytes),
            "sha256": sha256_bytes(raw_bytes),
        }
        parsed = parse_thpack(raw_bytes.decode("utf-8"), br)
        tot_b = 0
        min_ub = 100.0
        for inst in parsed:
            bpath = BLIND_DIR / f"{inst['name']}.clp3d"
            bhash = write_blind_clp3d(inst, bpath)
            tot_b += inst["total_boxes"]
            min_ub = min(min_ub, inst["vol_ub_pct"])
            instances.append({
                "name": inst["name"],
                "br_class": inst["br_class"],
                "problem_id": inst["problem_id"],
                "L": inst["L"],
                "W": inst["W"],
                "H": inst["H"],
                "container_vol": inst["container_vol"],
                "n_types": inst["n_types"],
                "total_boxes": inst["total_boxes"],
                "total_box_vol": inst["total_box_vol"],
                "vol_ub_pct": inst["vol_ub_pct"],
                "blind_file": f"official_data/blind/{inst['name']}.clp3d",
                "blind_sha256": bhash,
            })
        class_stats[f"BR{br}"] = {
            "n_instances": len(parsed),
            "n_types": parsed[0]["n_types"],
            "mean_boxes": tot_b / len(parsed),
            "min_vol_ub_pct": min_ub,
        }

    manifest = {
        "benchmark": "Official OR-Library Bischoff & Ratcliff (1995) 3D Container Loading Problem (BR1..BR7, thpack1..thpack7)",
        "source_base_url": BASE_URL,
        "total_instances": len(instances),
        "raw_files": raw_files,
        "class_stats": class_stats,
        "instances": instances,
    }
    mpath = DATA_DIR / "manifest_clp3d_700_sha256.json"
    mpath.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"FETCHED ALL {len(instances)} OFFICIAL OR-LIBRARY BR1..BR7 INSTANCES!")
    for k, v in class_stats.items():
        print(f"  {k}: n={v['n_instances']} types={v['n_types']:2d} mean_boxes={v['mean_boxes']:.1f} min_vol_ub={v['min_vol_ub_pct']:.2f}%")


if __name__ == "__main__":
    main()
