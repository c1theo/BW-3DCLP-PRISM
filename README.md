# BW-3DCLP-PRISM

**Clean-Room Native C++20/OpenMP Solver for the Three-Dimensional Single Container Loading Problem (3D-CLP, Strict 100% Full Base Support)**  
Authors: **Deen Aslam, Theo Coleman** ([BespokeWorks AI Ltd](https://bespokeworks.ai)) | Preprint #198 (`CC-BY-4.0`) | Code (`MIT`)

## Headline Verified Results (All 700 Official OR-Library Bischoff-Ratcliff BR1-BR7 Benchmarks)

- **Overall Mean Volume Utilization (Strict 100% Full Base Support):** **`93.4231%`** (`93.3695%` median, max **`97.87%`**, `689/700 >= 90%`, `570/700 >= 92%`, `241/700 >= 94%`) in `176.9s` total (`0.75s`/inst, `$0.00` cloud spend).
- **Per-Class Means (`100` inst/class):** `BR1 94.13%` (med `94.53%`), `BR2 94.21%` (med `94.41%`), `BR3 93.97%` (med `94.06%`), `BR4 93.70%`, `BR5 93.09%`, `BR6 92.90%`, `BR7 91.96%`.
- **Controlled 1T Equal-Time Ablation (`2,800` runs, `N = 700`):** **`91.5900%`** mean (`292/700 >= 92%`) vs `SingleBox_DBL_Greedy` (`72.5449%`, `700W-0L p=1.43e-116`), `SimpleBlock_VCS_Greedy` (`83.2774%`, `693W-7L p=2.86e-116`), and `GeneralBlock_MultiStart_Abl` (`90.4806%`, `537W-142L p=9.49e-59`).
- **Independent Zero-Trust Replay:** ALL **`700 / 700`** persisted `.clp3d.json` certificates (`results/certs/`) verified across `88,384` placed boxes, `1,073,755` pairwise 3D non-overlap checks, and `68,803` exact integer 100% base-support checks (`0` violations, `0` volume drift, `15/15` hostile negative controls rejected, `5/5` pytest PASS).

![BW-3DCLP-PRISM 4-Panel Dashboard](results/clp3d_prism_dashboard.png)

## Quick Reproduce

```bash
python fetch_clp3d_orlib.py
g++ -O3 -march=native -fopenmp -std=c++20 -Wall -Wextra -Werror bw_clp3d_prism.cpp -o bw_clp3d_prism
./bw_clp3d_prism --self-test
python -m pytest -v test_clp3d_op16.py
```
