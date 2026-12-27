"""Zero-shared-code independent exact integer verifier for 3D Container Loading Problem
(3D-CLP) with orientation admissibility and strict 100% full base-support gravity stability.

Verifies every placement against strictly blind .clp3d inputs:
  1. Exact integer coordinates and dimensions (zero floats).
  2. Orientation admissibility (vertical dimension dz MUST have flag == 1).
  3. Box-type quantity conservation (used[t] <= qty[t]).
  4. Container bounds (0 <= x, x+dx <= L; 0 <= y, y+dy <= W; 0 <= z, z+dz <= H).
  5. Exact pairwise 3D strict non-overlap across all box pairs.
  6. Exact 100% full base-support gravity stability: for every box with z > 0, the sum
     of exact integer 2D footprint intersections with boxes having z_k + dz_k == z equals
     dx * dy (exact because pairwise 3D non-overlap guarantees boxes sharing top plane z
     have pairwise interior-disjoint 2D footprints).
  7. Exact 64-bit integer volume parity (0 drift) and utilization <= 100%.

ZERO hardcoded local paths: uses pathlib.Path(__file__).resolve().parent.
"""
from __future__ import annotations

import json
import pathlib
from collections import defaultdict
from typing import Any


def parse_blind_clp3d(path: pathlib.Path) -> dict[str, Any]:
    tokens = path.read_text(encoding="utf-8").split()
    pos = 0
    L = int(tokens[pos]); W = int(tokens[pos + 1]); H = int(tokens[pos + 2]); pos += 3
    n_types = int(tokens[pos]); pos += 1
    types = []
    for _ in range(n_types):
        l = int(tokens[pos]); fl = int(tokens[pos + 1])
        w = int(tokens[pos + 2]); fw = int(tokens[pos + 3])
        h = int(tokens[pos + 4]); fh = int(tokens[pos + 5])
        qty = int(tokens[pos + 6])
        pos += 7
        allowed_orientations: set[tuple[int, int, int]] = set()
        if fl == 1:
            allowed_orientations.add((w, h, l))
            allowed_orientations.add((h, w, l))
        if fw == 1:
            allowed_orientations.add((l, h, w))
            allowed_orientations.add((h, l, w))
        if fh == 1:
            allowed_orientations.add((l, w, h))
            allowed_orientations.add((w, l, h))
        types.append({
            "dims": (l, w, h),
            "flags": (fl, fw, fh),
            "qty": qty,
            "allowed_orientations": allowed_orientations,
        })
    assert pos == len(tokens), f"Trailing tokens in {path}"
    total_box_vol = sum(t["dims"][0] * t["dims"][1] * t["dims"][2] * t["qty"] for t in types)
    return {
        "L": L,
        "W": W,
        "H": H,
        "container_vol": L * W * H,
        "n_types": n_types,
        "types": types,
        "total_box_vol": total_box_vol,
    }


def verify_certificate(
    blind_path: pathlib.Path,
    cert: dict[str, Any],
    require_full_support: bool = True,
) -> dict[str, Any]:
    inst = parse_blind_clp3d(blind_path)
    L, W, H = inst["L"], inst["W"], inst["H"]
    n_types = inst["n_types"]
    types = inst["types"]

    if "placements" not in cert or not isinstance(cert["placements"], list):
        raise ValueError("Missing or non-list 'placements' in certificate")
    if "packed_vol" not in cert or not isinstance(cert["packed_vol"], int) or isinstance(cert["packed_vol"], bool):
        raise ValueError("Missing or non-integer 'packed_vol' in certificate")

    placements = cert["placements"]
    used = [0] * n_types
    boxes: list[tuple[int, int, int, int, int, int, int]] = []
    total_vol = 0

    for idx, p in enumerate(placements):
        if not isinstance(p, (list, tuple)) or len(p) != 7:
            raise ValueError(f"Placement {idx} must be 7-tuple [t, x, y, z, dx, dy, dz]")
        for v in p:
            if not isinstance(v, int) or isinstance(v, bool):
                raise ValueError(f"Placement {idx} contains non-integer value {v!r}")
        t, x, y, z, dx, dy, dz = p
        if not (0 <= t < n_types):
            raise ValueError(f"Placement {idx} invalid box type {t} (n_types={n_types})")
        if dx <= 0 or dy <= 0 or dz <= 0:
            raise ValueError(f"Placement {idx} non-positive dimensions {(dx, dy, dz)}")
        if (dx, dy, dz) not in types[t]["allowed_orientations"]:
            raise ValueError(
                f"Placement {idx} forbidden orientation {(dx, dy, dz)} for type {t} "
                f"(dims={types[t]['dims']}, flags={types[t]['flags']})"
            )
        if x < 0 or y < 0 or z < 0 or x + dx > L or y + dy > W or z + dz > H:
            raise ValueError(
                f"Placement {idx} out of container bounds: pos={(x, y, z)} dim={(dx, dy, dz)} vs {(L, W, H)}"
            )
        used[t] += 1
        if used[t] > types[t]["qty"]:
            raise ValueError(f"Box type {t} quantity exceeded: {used[t]} > {types[t]['qty']}")
        total_vol += dx * dy * dz
        boxes.append((x, y, z, x + dx, y + dy, z + dz, t))

    # Exact pairwise 3D strict non-overlap check (sweep sorted by x1)
    n_boxes = len(boxes)
    order = sorted(range(n_boxes), key=lambda i: boxes[i][0])
    pair_checks = 0
    for ii in range(n_boxes):
        a = boxes[order[ii]]
        ax1, ay1, az1, ax2, ay2, az2, _ = a
        for jj in range(ii + 1, n_boxes):
            b = boxes[order[jj]]
            if b[0] >= ax2:
                break
            pair_checks += 1
            if ay1 < b[4] and b[1] < ay2 and az1 < b[5] and b[2] < az2:
                raise ValueError(
                    f"3D box overlap detected between boxes {order[ii]} {a[:6]} and {order[jj]} {b[:6]}"
                )

    # Exact 100% full base-support check (exact integer sum of intersections at z_top == z)
    support_checks = 0
    if require_full_support:
        by_top_z: dict[int, list[tuple[int, int, int, int]]] = defaultdict(list)
        for ax1, ay1, az1, ax2, ay2, az2, _ in boxes:
            by_top_z[az2].append((ax1, ay1, ax2, ay2))
        for idx, (ax1, ay1, az1, ax2, ay2, az2, _) in enumerate(boxes):
            if az1 == 0:
                continue
            support_checks += 1
            need_area = (ax2 - ax1) * (ay2 - ay1)
            supp_area = 0
            for sx1, sy1, sx2, sy2 in by_top_z.get(az1, ()):
                ox = min(ax2, sx2) - max(ax1, sx1)
                if ox > 0:
                    oy = min(ay2, sy2) - max(ay1, sy1)
                    if oy > 0:
                        supp_area += ox * oy
            if supp_area != need_area:
                raise ValueError(
                    f"Full base-support violation on box {idx} at z={az1}: "
                    f"supported_area={supp_area} != base_area={need_area}"
                )

    if total_vol != cert["packed_vol"]:
        raise ValueError(f"Volume drift: computed {total_vol} != claimed {cert['packed_vol']}")
    if total_vol > inst["container_vol"]:
        raise ValueError(f"Impossible volume {total_vol} > container_vol {inst['container_vol']}")
    if total_vol > inst["total_box_vol"]:
        raise ValueError(f"Impossible volume {total_vol} > total_box_vol {inst['total_box_vol']}")

    util_pct = 100.0 * total_vol / inst["container_vol"]
    return {
        "n_boxes": n_boxes,
        "packed_vol": total_vol,
        "container_vol": inst["container_vol"],
        "util_pct": util_pct,
        "pair_checks": pair_checks,
        "support_checks": support_checks,
        "drift": 0,
    }


def verify_file(blind_path: pathlib.Path, cert_path: pathlib.Path, require_full_support: bool = True) -> dict[str, Any]:
    cert = json.loads(cert_path.read_text(encoding="utf-8"))
    return verify_certificate(blind_path, cert, require_full_support=require_full_support)


if __name__ == "__main__":
    import sys
    res = verify_file(pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2]))
    print(json.dumps(res, indent=2))
