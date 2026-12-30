# LS-DD: Computing and Optimizing Mixed Nash Equilibria in Integer Programming Games

Code, games and records of all runs for the paper of the same title by Hyunwoo Lee, Bainian Hao, Robert Hildebrand
and Carla Michini.

The players of an integer programming game each solve an integer program whose objective depends on the decisions of
the others. LS-DD has two parts.

- **L-SGM** computes one mixed Nash equilibrium (MNE). It follows the sampled generation method (SGM) of Carvalho,
  Lodi and Pedroso (2022) and solves the restricted games by Lemke's method with warm starts.
- **The exact formulation** optimizes over all MNEs of games with binary variables. It describes the strategies of
  each player by a decision diagram, and it finds an MNE of maximum or minimum welfare.

In the code and in the names of the files, L-SGM appears under its earlier name **PDO**.

## Check the results without Gurobi

Run all commands from the root folder. These need Python 3.10 or newer and NumPy only.

```sh
pip install numpy
python3 experiments/check_endpoints.py      # check the MNEs behind Table 6 in exact arithmetic
python3 table5_ablation/audit.py .          # check the separate tests behind Table 5
python3 experiments/summarize_local.py      # print the tables from the records
```

## Run the methods

Optimization needs Gurobi with a license that is not limited in size.

```sh
pip install -r requirements.txt
python3 tests/test_basic.py
```

```python
import sys; sys.path.insert(0, "code")
from ipgsolve import load_carvalho, solve_pdo
from ipgsolve.dd_game import solve_dd_sd
from ipgsolve.verify import certify

game = load_carvalho("instances/cnp70/Game_3_10_0.npy")
mne = solve_pdo(game).profile                              # L-SGM
best = solve_dd_sd(game, reduce=True, pi_bounds=True, start=mne)   # MNE of maximum welfare
print(certify(game, mne), best.stats["welfare_claimed"])
```

## Folders

| Folder | Content |
|---|---|
| `code/ipgsolve` | L-SGM (`double_oracle.py`, `lemke.py`), decision diagrams (`dd.py`), reductions (`reduce.py`), the exact formulation (`dd_game.py`), our implementation of eSGM (`esgm.py`), and the check of an MNE (`verify.py`) |
| `experiments` | scripts that run the methods and print the tables |
| `instances` | the games |
| `results` | records of all runs, with the machine, the versions and the command of each |
| `table5_ablation` | the tests of Table 5 with only one of the two changes |
| `tools` | changes to the public codes of SGM and ZERO, and how to build them |
| `tests` | tests |
| `docs/implementation.md` | details of the implementation, the tolerances and the runs |

## Where the tables come from

| Table | Command | Records |
|---|---|---|
| 1 | `summarize_local.py`, 1L and 1S | `results/local/{pdo,sgm,zero}_*cnp70*` |
| 2 | `summarize_local.py`, size ladder | `results/local/ladder_*` |
| 3 | `summarize_local.py`, ablation | `results/local/pdo_ablation.csv` |
| 4 | `summarize_local.py`, 2L | `results/local/scale_pdo_*_numba.csv`, `sgm_msgm_scale*`, `zero_*_scale*` |
| 5 | `summarize_local.py`, welfare, and `summarize_supplement.py` | `results/local/sd_*_welfare.csv` |
| 5, separate tests | `table5_ablation/audit.py .` | `table5_ablation/raw` |
| 6 | `check_endpoints.py` | `results/endpoints` |
| Supplement: CnP-PATH on larger games, lot sizing | `summarize_local.py`, 2L and 3L | `results/local` |
| Supplement: eSGM-WM, limit of one hour, diagram sizes | `summarize_supplement.py` | `results/local/{esgm_wm,pilot}_*` |

The scripts are in `experiments`. All runs were made on an Apple M4 Pro with Gurobi 12.0.3 and one thread per run. The
commit identifiers in the records refer to the repository in which the code was developed.

## Sources and licenses

The benchmark games and the published results of SGM come from
[Carvalho, Lodi and Pedroso](https://github.com/mxmmargarida/IPG), and we compare with
[ZERO](https://github.com/ds4dm/ZERO). [THIRD_PARTY.md](THIRD_PARTY.md) lists the files taken from or based on their
work, with their licenses.
