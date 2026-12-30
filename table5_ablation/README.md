# Separating the two changes in Table 5

Read summary.csv for class averages and results.csv for matched games. The basic and full rows come from sd_exact_welfare.csv and sd_reduced_welfare.csv in results/local. Those times were stored to two decimals. Each new row comes from one raw JSON record. Times are wall seconds, including model construction. The solver limit applies to optimization, so measured times can exceed 300 seconds. With a starting solution, its construction time is subtracted from the optimizer budget as in sd_welfare_scale.py.

| Mode | Dominance, item ordering and node bounds | L-SGM start |
|---|---|---|
| neither (basic) | off | off |
| reductions | on | off |
| start | off | on |
| both (full) | on | on |

One thread per run, six concurrent jobs, same local machine and Gurobi 12.0.3. See raw/environment.json. The original two columns used six and four concurrent jobs respectively. Compare proof counts before interpreting small timing differences. The original basic run records bddc368. The full run records 945b89f, which lacks the reductions and start switches. The first commit containing that driver and both switches is 95a01e0, recorded 75 seconds after the full run began. We used that unmodified revision for both new settings. The original working tree cannot be reconstructed with certainty from its recorded HEAD. The audit checks the diagram arc counts against the corresponding original run for each player and game.

A proof requires a checked profile and Gurobi optimal status at the historical tolerances. The at_reference column counts welfare matching the independently recorded maximum, allowing the two-decimal resolution of the older CSVs. It does not count proofs. New profiles are independently reconstructed and checked against all binary deviations by experiments/check_endpoints.py. Rational probabilities in rational.json follow player and support order in the raw record. Solver bounds remain numerical.

## Reproduce

Run from the repository root. The first command checks the recorded runs and does not need Gurobi.

```sh
python3 table5_ablation/audit.py .
```

The folder `historical/` contains the solver code of revision 95a01e0, which was used for these runs. To repeat the
runs, work in a new folder, so that the recorded files are kept.

```sh
mkdir -p fresh/instances
cp -r table5_ablation/historical/code fresh/
cp -r instances/cnp70 fresh/instances/
cp table5_ablation/run.py table5_ablation/audit.py fresh/
python3 fresh/run.py fresh
python3 fresh/audit.py .
```
