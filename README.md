# Sharp amplification bounds and grounding-dependent growth in Laplacian networks

Code, data and figures for the paper of the same title by Sakib Shahrear Avro (The University of Texas at El Paso).

Adding edges to a grounded graph Laplacian `A = H + L` lowers the response energy but can raise the largest nodal response to an unchanged nonnegative forcing. The code computes the worst-case ratio of the peaks (Γ), the bounds proved in the paper, and the certification of safe augmentations. The proofs do not depend on the computations.

## Setup

Python 3 and `gcc` on Linux or macOS; on Windows use WSL. The C library is compiled on first use.

    pip install -r requirements.txt

Tested on Linux with Python 3.13, numpy 2.5, scipy 1.18, pandas 3.0, matplotlib 3.11 and gcc 13.3.

## Quick check (a few minutes)

    python check_safe_edges.py
    python check_algorithm1.py
    python independent_check.py
    python make_figures.py

`make_figures.py` redraws all figures from the stored data. `independent_check.py` recomputes a sample of the stored results with separate code; every line should begin with `pass`.

## Certify your own network (Algorithm 1)

```python
from fractions import Fraction as Fr
from check_algorithm1 import certify

# groundings; original and added conductances as {(i, j): value} with i < j, vertices numbered from 0
print(certify([1, 1, 1], {(0, 1): Fr(1)}, {(0, 2): Fr(1), (1, 2): Fr(1, 2)}, Fr(1, 1000)))
```

The result is `never`, `t*=0`, or `threshold` with rational numbers `(lower, upper, first endpoint)` such that `lower < t* <= upper`. In this example (Figure 6) the exact value is `t* = 2`. Give all numbers as integers or fractions. All tests are made in rational arithmetic. Floating point is used only to choose the first endpoint, which is then verified.

## Full reproduction (about 40 minutes on two cores)

Run in this order, because two of the check scripts add columns to `data/F_random_networks.csv`.

    python run_experiments.py              # about 25 minutes
    python run_algorithm_audit.py          # about 5 minutes; measured times depend on the machine
    python check_bounds.py                 # about 5 minutes
    python check_thresholds.py
    python check_algorithm1.py
    python check_safe_edges.py
    python check_sparsity.py
    python check_branch_certificates.py
    python independent_check.py
    python make_figures.py

`python run_experiments.py DEH` runs only the paths, the overlapping branches and the safety experiments (seconds).

## Where each result of the paper is checked

| Paper | Script | Data |
|---|---|---|
| Theorem 3.3, Figure 2, small topologies | `run_experiments.py` (stages A, B, D) | `A_*.csv`, `D_alternating_paths.csv` |
| Theorem 4.1, random networks, Table 2, Figure 7 | `run_experiments.py` (F), `check_bounds.py`, `check_thresholds.py` | `F_random_networks.csv`, `second_solver.csv` |
| Theorem 5.1, Figure 4 | `run_experiments.py` (E), `run_algorithm_audit.py`, `check_bounds.py` | `E_*.csv`, `K_*.csv`, `branches_solved.csv`, `theorem51_parameters.csv` |
| Theorem 6.1, Figure 4d | `run_experiments.py` (G) | `G_*.csv` |
| Corollary 7.2 (majorization) | `check_bounds.py` | `majorization.csv` |
| Theorem 7.3 | `check_safe_edges.py`, `run_experiments.py` (H) | `safe_edge_checks.csv`, `H_*.csv` |
| Theorems 7.7 and 7.8, Figures 5 and 6 | `check_thresholds.py` | `threshold_checks.csv`, `regimes.csv` |
| Corollary 7.10, Algorithm 1, formula (7.8) | `check_algorithm1.py` | `algorithm1_*.csv` |
| Proposition 7.13 | `check_sparsity.py` | `sparsity_checks.csv` |
| Table 1, branches | `check_branch_certificates.py` | `branch_certificates.csv` |
| Supplementary Figure S1 (solver) | `run_algorithm_audit.py` | `J_*.csv` |

`core.c` and `net.py` hold the solver, the search for the alternation number τ, the enumeration of topologies and two reference solvers. `reduced.py` is the reduced active-set method in floating point and rational arithmetic. `data/I_reference_checks.csv`, `data/table2_topologies.csv` and `data/table3_random.csv` are stored summaries of earlier runs and are not rewritten by the scripts.

## Citation

Please cite the paper; see also `CITATION.cff`.
