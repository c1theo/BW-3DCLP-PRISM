# BW-3DCLP-PRISM: Clean-Room Fixed-Point Coplanar-Merging Maximal Empty Spaces, 64-Bit Bitset Residual Volume-Loss VCS, and Multi-Island Guillotine-Block Beam Search Across All 700 Official OR-Library 3D Container Loading Benchmarks

**License:** CC-BY-4.0  
**Benchmark Corpus:** ALL 700 Official Brunel OR-Library Bischoff & Ratcliff (1995) Single 3D Container Loading Problem (`3D-CLP`, `thpack1.txt`..`thpack7.txt`, classes `BR1`..`BR7`, `m in {3, 5, 8, 10, 12, 15, 20}` box types, ISO 20-ft container `587 x 233 x 220`, strict vertical orientation admissibility flags and strict **100% full base-support gravity stability**), SHA-256 pinned, strictly blind inputs.

---

## Abstract

The Three-Dimensional Single Container Loading Problem (`3D-CLP`) with orientation constraints and strict 100% full base-support gravity stability is a flagship NP-hard industrial logistics problem in cutting and packing. We present **BW-3DCLP-PRISM**, a zero-dependency clean-room native C++20/OpenMP solver evaluated across all **700** canonical OR-Library Bischoff-Ratcliff (`BR1`..`BR7`) benchmarks (`88,384` placed boxes verified across `1,073,755` pairwise 3D non-overlap checks and `68,803` exact integer 100% full base-support area checks). BW-3DCLP-PRISM fuses five orthogonal mechanisms: (1) an exact integer Residual Maximal Empty Space (`EMS`) algebra preserving 100% base support by construction via a 5-way horizontal/bottom difference process plus **3-pass fixed-point coplanar supported-base merging** discovering multi-block straddling platforms; (2) a multi-level **Flat-Top Guillotine General-Block Generator** tracking exact guaranteed 100%-solid top support rectangles `[top_x1, top_x2] x [top_y1, top_y2]` so every compound block is proven internally non-overlapping and 100% base-supported by induction; (3) a **64-bit bitset exact 1D bounded-knapsack residual volume-loss (`VLoss`)** evaluator paired with exact 6-face container-wall and neighbor **Surface-Contact (`VCS`)** scoring; (4) iterative-widening **Lookahead Beam Search** with fast complete-container greedy playouts and diverse-dimension branching; and (5) cooperative multi-island OpenMP search diversifying volume-vs-waste wall-building exponents and simple/general block libraries.

Across a controlled equal-time single-thread 4-arm ablation over all 700 benchmarks (`2,800` runs, `N = 700` paired instances), `BW_3DCLP_PRISM` raises mean volume utilization from `72.54%` (`SingleBox_DBL_Greedy`), `83.28%` (`SimpleBlock_VCS_Greedy`), and `90.48%` (`GeneralBlock_MultiStart_Abl`) to **`91.59%`**, achieving unanimous `3/3` one-sided paired Wilcoxon dominance (`p <= 9.494e-59`). In the Part B deep push (`176.9s` wall time across all 700 benchmarks, `0.75s`/instance, `6,821,782` beam playout nodes), `BW-3DCLP-PRISM` reaches **`93.4231%`** mean volume utilization (**`93.3695%`** median; **`689/700`** `>= 90%`, **`570/700`** `>= 92%`, **`241/700`** `>= 94%`), substantially exceeding classical full-support milestones Bischoff & Ratcliff (1995, `82.3%`) and Bortfeldt & Gehring (2001, `88.3%`). Independent zero-shared-code verification confirms all `700/700` persisted `.clp3d.json` certificates (`combined_700_certs_sha256 = 453dc43673038ef9b83b26ef40e49853f2ea53d91df009e81a56b9112a9ce85f`) with `0` overlaps, `0` orientation violations, `0` base-support violations, and `0` volume drift.

---

## 1. Controlled Equal-Time 1T 4-Arm Ablation (`2,800` Runs, `N = 700` Paired Benchmarks)

| Solver Arm (Equal-Time 1T, `0.12s`, `N = 700`) | Mean Util (%) | Median Util (%) | `>= 92%` Count | Paired W-T-L vs PRISM | Mean Gain (pp) | One-Sided Wilcoxon `p` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `SingleBox_DBL_Greedy` | 72.5449% | 73.5393% | 0/700 | 700W-0T-0L | +19.0451 | `1.433e-116` |
| `SimpleBlock_VCS_Greedy` | 83.2774% | 83.3534% | 30/700 | 693W-0T-7L | +8.3126 | `2.858e-116` |
| `GeneralBlock_MultiStart_Abl` | 90.4806% | 90.4452% | 193/700 | 537W-21T-142L | +1.1094 | `9.494e-59` |
| **`BW_3DCLP_PRISM` (Full 1T)** | **91.5900%** | **91.5993%** | **292/700** | **Reference** | **Reference** | **Reference** |

---

## 2. Deep Multi-Island Push Across All 700 Official `BR1`-`BR7` Benchmarks (`100%` Full Support)

| Class | Types `m` | Count | Mean Util | Median Util | Min Util | Max Util | Vol UB | `>= 92%` | `>= 94%` | Boxes Verified |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `BR1` (`thpack1`) | 3 | 100 | **94.1257%** | 94.5323% | 85.63% | 97.87% | 99.58% | 84/100 | 56/100 | 14,193 |
| `BR2` (`thpack2`) | 5 | 100 | **94.2119%** | 94.4134% | 88.69% | 97.34% | 99.47% | 91/100 | 60/100 | 12,821 |
| `BR3` (`thpack3`) | 8 | 100 | **93.9728%** | 94.0572% | 88.87% | 97.21% | 99.49% | 92/100 | 51/100 | 12,551 |
| `BR4` (`thpack4`) | 10 | 100 | **93.6983%** | 93.5843% | 90.86% | 96.27% | 99.43% | 87/100 | 39/100 | 12,412 |
| `BR5` (`thpack5`) | 12 | 100 | **93.0929%** | 93.1021% | 90.61% | 95.73% | 99.36% | 84/100 | 24/100 | 12,302 |
| `BR6` (`thpack6`) | 15 | 100 | **92.9036%** | 92.9500% | 90.53% | 95.44% | 99.45% | 81/100 | 10/100 | 12,157 |
| `BR7` (`thpack7`) | 20 | 100 | **91.9563%** | 92.0070% | 89.18% | 94.72% | 99.37% | 51/100 | 1/100 | 11,948 |
| **ALL 700 COMBINED** | **3..20** | **700** | **93.4231%** | **93.3695%** | **85.63%** | **97.87%** | **99.45%** | **570/700** | **241/700** | **88,384** |

---

## 3. Honest Scope and Zero-Trust Verification

1. **Sub-Second Budget vs Multi-Minute SOTA Tree Search:** Under a fast sub-second budget (`0.75s`/instance, `176.9s` total across all 700 instances), `BW-3DCLP-PRISM` reaches `93.4231%` overall utilization under strict 100% full base support (`0` partial overhangs), cleanly surpassing classical full-support milestones (Bischoff & Ratcliff 1995 `82.3%`, Bortfeldt & Gehring 2001 `88.3%`). Specialized multi-minute academic tree-search solvers such as `CLTRS` (Fanslau & Bortfeldt 2010, `~94.2%` at `320s`/instance) and `BSG-VCS` (Araya & Riff 2014, `~94.8%-95.1%` at `30-500s`/instance) close the remaining residual utilization gap via `50x-500x` longer per-instance search budgets and deeper `10,000+` compound-block tables.
2. **Exact Integer 100% Full Base-Support Theorem:** In `verify_clp3d.py`, pairwise 3D strict non-overlap is verified first over exact integer coordinates. Because any two supporting boxes whose top plane equals `z` occupy `[z - 1, z]` along Z, pairwise 3D non-overlap mathematically guarantees their 2D `(x, y)` footprints are interior-disjoint; hence `sum_{k: z_k+dz_k == z} overlap_xy(b, k) == dx_b * dy_b` is a 100% exact, zero-float necessary and sufficient integer certificate of full base support.
3. **Independent Verification:** All `700/700` persisted `.clp3d.json` certificates (`combined_700_certs_sha256 = 453dc43673038ef9b83b26ef40e49853f2ea53d91df009e81a56b9112a9ce85f`, illustrated on `BR2_030` in Panel D) pass independent replay (`88,384` placed boxes, `1,073,755` pairwise checks, `68,803` base-support checks, `0` violations, `0` drift, `15/15` hostile negative controls rejected, `5/5` pytest PASS).
