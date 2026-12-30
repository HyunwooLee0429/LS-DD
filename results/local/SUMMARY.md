Environment: Apple M4 Pro, 14 cores, 24 GB, Darwin 15.5, Python 3.12.12, Gurobi 12.0.3 (full (academic named-user)), 1 thread per solve.

## Table 1L: 70 CnP instances, same machine (time limit 300 s; CnP re-impl 120 s)
| n | m | PDO sgm (s) | PDO max (s) | PDO cert | ZERO CnP-PATH C=1 found (cert) / sgm | ZERO CnP-PATH C=0 found (cert) / sgm | ZERO CnP-MIP C=0 found (cert) / sgm | ZERO CnP-MIP-Q C=0 found (cert) / sgm | ZERO CnP-MIP C=1 found (cert) / sgm | ZERO CnP-MIP-Q C=1 found (cert) / sgm | CnP re-impl solved / sgm | published CnP-PATH sgm |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 3 | 10 | 0.0014 | 0.002 | 10/10 | 10/10 (10) / 0.01 | 10/10 (10) / 0.01 | 10/10 (10) / 0.91 | 10/10 (10) / 0.13 | 10/10 (10) / 0.99 | 10/10 (10) / 1.96 | 10/10 / 0.10 | 0.03 |
| 2 | 20 | 0.0015 | 0.003 | 10/10 | 10/10 (10) / 0.01 | 10/10 (9) / 0.02 | 8/10 (7) / 12.19 | 10/10 (10) / 4.91 | 10/10 (10) / 8.55 | 10/10 (10) / 0.62 | 10/10 / 0.11 | 0.03 |
| 3 | 20 | 0.0022 | 0.004 | 10/10 | 10/10 (9) / 0.03 | 10/10 (9) / 0.03 | 5/10 (5) / 102.26 | 7/10 (6) / 32.94 | 5/10 (5) / 88.49 | 6/10 (6) / 67.44 | 9/10 / 4.60 | 0.07 |
| 2 | 40 | 0.0038 | 0.006 | 10/10 | 10/10 (9) / 0.28 | 10/10 (9) / 0.35 | 4/10 (4) / 94.64 | 4/10 (4) / 70.43 | 4/10 (4) / 96.79 | 5/10 (5) / 49.95 | 9/10 / 14.80 | 0.62 |
| 3 | 40 | 0.0061 | 0.013 | 10/10 | 10/10 (10) / 0.49 | 10/10 (8) / 0.42 | 1/10 (1) / 213.56 | 2/10 (2) / 147.26 | 1/10 (1) / 212.35 | 3/10 (3) / 134.40 | 8/10 / 29.72 | 0.79 |
| 2 | 80 | 0.0057 | 0.011 | 10/10 | 10/10 (10) / 2.54 | 10/10 (9) / 2.26 | 4/10 (4) / 100.00 | 7/10 (7) / 22.15 | 5/10 (5) / 79.08 | 7/10 (7) / 23.18 | 9/10 / 17.12 | 4.93 |
| 2 | 100 | 0.0078 | 0.015 | 10/10 | 10/10 (7) / 8.88 | 10/10 (7) / 11.12 | 3/10 (3) / 124.51 | 7/10 (5) / 42.26 | 5/10 (4) / 64.13 | 7/10 (6) / 28.61 | 5/10 / 45.31 | 14.56 |

"found": ZERO reported an equilibrium; "(cert)": of those, how many pass our 1e-6 certificate. Unsolved runs count at the time limit in the sgm.

PDO vs ZERO CnP-PATH C=1 on the 70 instances ZERO solved: PDO sgm 0.0041 s, ZERO 1.441 s; median ratio 47.3x; PDO faster on 70/70.
  CnP-PATH C=1: found 70/70, certified 65, time limit 0.
PDO vs ZERO CnP-PATH C=0 on the 70 instances ZERO solved: PDO sgm 0.0041 s, ZERO 1.590 s; median ratio 41.6x; PDO faster on 70/70.
  CnP-PATH C=0: found 70/70, certified 61, time limit 0.
PDO vs ZERO CnP-MIP C=0 on the 35 instances ZERO solved: PDO sgm 0.0024 s, ZERO 6.417 s; median ratio 236.4x; PDO faster on 35/35.
  CnP-MIP C=0: found 35/70, certified 34, time limit 35.
PDO vs ZERO CnP-MIP-Q C=0 on the 47 instances ZERO solved: PDO sgm 0.0031 s, ZERO 4.156 s; median ratio 222.9x; PDO faster on 47/47.
  CnP-MIP-Q C=0: found 47/70, certified 44, time limit 23.
PDO vs ZERO CnP-MIP C=1 on the 40 instances ZERO solved: PDO sgm 0.0028 s, ZERO 8.033 s; median ratio 452.2x; PDO faster on 40/40.
  CnP-MIP C=1: found 40/70, certified 39, time limit 30.
PDO vs ZERO CnP-MIP-Q C=1 on the 48 instances ZERO solved: PDO sgm 0.0032 s, ZERO 4.377 s; median ratio 233.8x; PDO faster on 48/48.
  CnP-MIP-Q C=1: found 48/70, certified 47, time limit 22.
CnP-PATH C=1 needs >= 1 s or fails on 17 instances (median 3.3 s); PDO faster on 17/17; PDO max over all 70: 0.015 s.
Means outside conv(X_p) among reported equilibria (C=1 PATH and the MIP runs): 12, largest l1 distance 8.7e-03.

## Table 1S: original SGM / m-SGM on the 70 CnP instances (same machine, 1 thread, 300 s)
| n | m | PDO sgm (s) | m-SGM found (cert) / sgm | SGM found (cert) / sgm | published SGM sgm (#TL) |
|---|---|---|---|---|---|
| 3 | 10 | 0.0014 | 10/10 (10) / 0.01 | 10/10 (10) / 0.01 | 2.11 (0) |
| 2 | 20 | 0.0015 | 10/10 (10) / 0.01 | 10/10 (10) / 0.01 | 0.01 (0) |
| 3 | 20 | 0.0022 | 10/10 (10) / 0.09 | 10/10 (10) / 0.16 | 0.20 (0) |
| 2 | 40 | 0.0038 | 10/10 (10) / 0.56 | 10/10 (10) / 0.98 | 1.26 (0) |
| 3 | 40 | 0.0061 | 8/10 (8) / 11.12 | 8/10 (8) / 12.36 | 27.04 (2) |
| 2 | 80 | 0.0057 | 9/10 (9) / 6.52 | 9/10 (9) / 8.77 | 14.97 (1) |
| 2 | 100 | 0.0078 | 8/10 (8) / 22.01 | 8/10 (8) / 30.07 | 77.13 (3) |
m-SGM: needs >= 1 s or fails on 16 instances; PDO max on those 0.015 s; PDO faster on 16/16.
SGM: needs >= 1 s or fails on 20 instances; PDO max on those 0.015 s; PDO faster on 20/20.

## Table 2L: scaling, same machine (PDO with compiled Lemke; 300 s for every method; every unsolved run counts 300 s in the sgm, whatever its actual stopping time)
| family | n | m | constraints | PDO solved+cert | PDO sgm (s) | PDO max over solved (s) | PDO before compiled Lemke (120 s on the last five classes, actual times): solved / sgm | ZERO CnP-PATH found (cert) / sgm | ZERO failure modes | m-SGM found (cert) / sgm |
|---|---|---|---|---|---|---|---|---|---|---|
| kp | 2 | 200 | 1 | 10/10 | 0.04 | 0.1 | 10/10 / 0.06 | 7/10 (5) / 122.96 | 3 Numerical | 0/10 (0) / 300.00 |
| kp | 2 | 400 | 1 | 10/10 | 0.25 | 0.6 | 10/10 / 0.37 | 0/10 (0) / 300.00 | 8 TimeLimit, 2 Numerical | 0/10 (0) / 300.00 |
| kp | 3 | 100 | 1 | 10/10 | 0.03 | 0.1 | 10/10 / 0.03 | 9/10 (4) / 17.63 | 1 Numerical | 0/10 (0) / 300.00 |
| kp | 3 | 200 | 1 | 10/10 | 0.20 | 0.4 | 10/10 / 0.36 | 4/10 (4) / 194.11 | 6 Numerical | 0/10 (0) / 300.00 |
| kp | 5 | 50 | 1 | 10/10 | 0.04 | 0.1 | 10/10 / 0.05 | 1/10 (1) / 210.77 | 9 Numerical | 0/10 (0) / 300.00 |
| kp | 5 | 100 | 1 | 10/10 | 0.11 | 0.2 | 10/10 / 0.20 | 0/10 (0) / 300.00 | 10 Numerical | 0/10 (0) / 300.00 |
| kp | 10 | 50 | 1 | 10/10 | 0.48 | 2.2 | 10/10 / 1.16 | 0/10 (0) / 300.00 | 10 Numerical | 0/10 (0) / 300.00 |
| mkp | 3 | 50 | 5 | 10/10 | 0.74 | 1.6 | 10/10 / 0.68 | 0/10 (0) / 300.00 | 8 Numerical, 2 NashEqNotFound | 3/10 (3) / 137.36 |
| mkp | 5 | 50 | 5 | 10/10 | 1.42 | 4.8 | 10/10 / 1.34 | 0/10 (0) / 300.00 | 10 Numerical | 0/10 (0) / 300.00 |
| mkp | 3 | 100 | 10 | 10/10 | 15.28 | 293.4 | 9/10 / 12.91 | 0/10 (0) / 300.00 | 10 Numerical | 0/10 (0) / 300.00 |
| kp | 20 | 50 | 1 | 4/10 | 137.28 | 178.8 | 2/10 / 99.68 | 0/10 (0) / 300.00 | 10 Numerical | 0/10 (0) / 300.00 |
| kp | 10 | 100 | 1 | 5/10 | 93.21 | 219.7 | 3/10 / 82.79 | 0/10 (0) / 300.00 | 10 Numerical | 0/10 (0) / 300.00 |

## Welfare: exact DD strong-duality MIQCP, plain vs reduced (dominance + ordering + pi bounds + PDO start), 300 s
| n | m | plain: proven | plain mean time | reduced: proven | reduced mean time (incl. PDO) | reduced: median gap (unproven) | reduced mean SW (proven) | ZERO CnP-MIP-Q cert / mean SW (same inst.) | PDO mean SW | published CnP-MIP-Q |
|---|---|---|---|---|---|---|---|---|---|---|
| 3 | 10 | 10/10 | 0.1 | 10/10 | 0.0 | nan% | 813.2 | 10/10 / 774.8 | 748.0 | 812.5 |
| 2 | 20 | 10/10 | 9.4 | 10/10 | 0.1 | nan% | 684.0 | 10/10 / 675.0 | 658.3 | 684.2 |
| 3 | 20 | 1/10 | 293.5 | 10/10 | 45.1 | nan% | 1491.0 | 6/10 / 1436.3 | 1355.3 | 1489.0 |
| 2 | 40 | 0/10 | 304.2 | 5/10 | 154.8 | 13.5% | 1345.8 | 2/5 / 1304.5 | 1321.7 | 1433.1 |
| 3 | 40 | 0/10 | 305.9 | 0/10 | 300.4 | 13.0% | nan | 0/0 / nan | nan | 2991.8 |
| 2 | 80 | 0/0 | nan | 1/10 | 272.6 | 7.8% | 3917.0 | 1/1 / 3913.0 | 3837.0 | 3128.0 |
| 2 | 100 | 0/0 | nan | 0/10 | 305.1 | 17.0% | nan | 0/0 / nan | nan | 3750.4 |
Mean SW columns are over the instances the reduced model proved optimal, so they compare like with like.

## Table 3L: lot-sizing games (Carvalho et al.; continuous production, own-quadratic payoffs), 300 s
| n | T | variables/player | PDO cert / sgm (max) | m-SGM found (cert) / sgm (max) | SGM found (cert) / sgm (max) | pure NE (PDO) |
|---|---|---|---|---|---|---|
| 2 | 10 | 41 | 10/10 / 0.041 (0.05) | 10/10 (10) / 0.046 (0.05) | 10/10 (10) / 0.044 (0.05) | 10/10 |
| 3 | 10 | 41 | 10/10 / 0.087 (0.11) | 10/10 (10) / 0.135 (0.15) | 10/10 (10) / 0.124 (0.15) | 10/10 |
| 2 | 20 | 81 | 10/10 / 0.068 (0.09) | 10/10 (4) / 0.089 (0.10) | 10/10 (4) / 0.089 (0.11) | 10/10 |
| 3 | 20 | 81 | 10/10 / 0.118 (0.16) | 10/10 (2) / 0.201 (0.27) | 10/10 (2) / 0.187 (0.24) | 10/10 |
| 2 | 50 | 201 | 10/10 / 0.146 (0.19) | 10/10 (3) / 0.323 (0.36) | 10/10 (3) / 0.315 (0.40) | 10/10 |
| 3 | 50 | 201 | 10/10 / 0.265 (0.48) | 10/10 (4) / 0.642 (0.78) | 10/10 (4) / 0.609 (0.72) | 10/10 |
| 2 | 100 | 401 | 10/10 / 0.274 (0.35) | 10/10 (4) / 0.984 (1.08) | 10/10 (4) / 0.982 (1.03) | 10/10 |
| 3 | 100 | 401 | 10/10 / 0.554 (0.74) | 10/10 (4) / 1.893 (2.71) | 10/10 (4) / 1.784 (2.46) | 10/10 |

Scaling: PDO solves 109/120; ZERO CnP-PATH finds 21 (14 certified).
Where CnP-PATH fails or needs >= 60 s (110 instances): PDO solves 99, median 0.24 s, max 293.4 s.
On the 21 instances CnP-PATH solves: PDO solves 21, faster on 21; medians 0.03 s vs 62.5 s.
ZERO statuses: {'NashEqFound': 21, 'Numerical': 89, 'TimeLimit': 8, 'NashEqNotFound': 2}
Cause of the 'Numerical' runs: {'PATH termination code 2': 85, "PATH solved the LCP; ZERO's check failed (invalid payoff relation)": 4}
Games with >= 5 players: 59/60 Numerical, 1 found; multi-constraint games: 28/30 Numerical, 0 found.

## Solve paths (190 knapsack instances, 300.0 s)
16055 restricted solves: 9891 warm-started Lemke, 2526 Lemke from the identity basis, 194 after the perturbation/exact fallbacks, 3444 inexact first-order steps.
Inexact steps occur on 19 instances ({'10x50': 1, '20x50': 10, '10x100': 8}); 8 of them still end certified. 171 instances never leave the exact path (CnP-70 inexact steps: 0).
Unsolved: 11 ({'time_limit': 11}); of these 11 took inexact steps.

## Ablation: PDO with SGM's strategy generation (120 s; solved / sgm / mean iterations)
| instances | pdo | no_brd_start | one_player_per_iter | no_active_set | sgm_like |
|---|---|---|---|---|---|
| CnP-70 | 70/70 / 0.010 / 6 | 70/70 / 0.005 / 10 | 70/70 / 0.006 / 9 | 70/70 / 0.004 / 6 | 70/70 / 0.008 / 14 |
| 2x200 | 10/10 / 0.051 / 36 | 10/10 / 0.046 / 40 | 10/10 / 0.065 / 52 | 10/10 / 0.049 / 36 | 10/10 / 0.061 / 56 |
| 3x100 | 10/10 / 0.028 / 23 | 10/10 / 0.030 / 29 | 10/10 / 0.052 / 49 | 10/10 / 0.025 / 22 | 10/10 / 0.067 / 69 |
| 5x50 | 10/10 / 0.042 / 21 | 10/10 / 0.042 / 23 | 10/10 / 0.111 / 65 | 10/10 / 0.040 / 21 | 10/10 / 0.097 / 69 |
| 10x50 | 10/10 / 0.495 / 33 | 10/10 / 0.555 / 43 | 10/10 / 1.672 / 210 | 10/10 / 3.398 / 37 | 9/10 / 8.288 / 250 |
sgm_like on the 16 instances where m-SGM needs >= 1 s or fails: solved 16, max 0.025 s.

## Check: exhaustive-strategy welfare MIP vs decision-diagram model (300 s)
n=2 m=5: enumeration proves 10/10 (mean 0.0 s, max 0.0 s; 22-43 strategies); diagram model proves 10/10 (mean 0.005 s; 29-43 arcs); same optimum on 10, different on 0.
n=3 m=5: enumeration proves 10/10 (mean 0.3 s, max 0.6 s; 39-64 strategies); diagram model proves 10/10 (mean 0.016 s; 51-66 arcs); same optimum on 10, different on 0.
n=2 m=7: enumeration proves 10/10 (mean 0.4 s, max 1.0 s; 89-149 strategies); diagram model proves 10/10 (mean 0.016 s; 65-100 arcs); same optimum on 10, different on 0.
n=3 m=7: enumeration proves 8/10 (mean 65.7 s, max 300.0 s; 91-320 strategies); diagram model proves 10/10 (mean 0.048 s; 81-136 arcs); same optimum on 8, different on 0.
n=3 m=10: enumeration proves 0/10 (mean 300.1 s, max 300.2 s; 1105-1874 strategies); diagram model proves 10/10 (mean 0.174 s; 349-393 arcs); same optimum on 0, different on 0.

## Check: per-arc big-M vs one strong-duality constraint (120 s)
n=2 m=5: big-M proves 10/10, mean 0.06 s; strong duality proves 10/10, mean 0.005 s; ratio of means 12x; same optimum on 10/10.
n=3 m=5: big-M proves 10/10, mean 0.75 s; strong duality proves 10/10, mean 0.015 s; ratio of means 49x; same optimum on 10/10.
n=2 m=7: big-M proves 10/10, mean 8.42 s; strong duality proves 10/10, mean 0.015 s; ratio of means 546x; same optimum on 10/10.
n=3 m=7: big-M proves 6/10, mean 71.13 s; strong duality proves 10/10, mean 0.049 s; ratio of means 1455x; same optimum on 6/6.

## Check: compiled revised Lemke vs dense tableau on the restricted games of real PDO runs
1309 calls (N up to 137): identical outcome, pivot count and final basis on 1308. On the 122 calls with >= 200 pivots the tableau takes 3.8-5.7 times as long (10%-90% quantiles; median 4.4).

## m-SGM size ladder (same generator, 10 instances per size, 600 s; Cut-and-Play not run)
| n | m | m-SGM: < 1 s | 1-100 s | 100-600 s | time limit | m-SGM median (s) | PDO solved | PDO median (s) | PDO max (s) |
|---|---|---|---|---|---|---|---|---|---|
| 2 | 80 | 5 | 4 | 0 | 1 | 1.3 | 10/10 | 0.005 | 0.011 |
| 2 | 100 | 4 | 4 | 0 | 2 | 8.1 | 10/10 | 0.008 | 0.015 |
| 2 | 120 | 2 | 1 | 1 | 6 | > 600 | 10/10 | 0.010 | 0.051 |
| 2 | 140 | 1 | 1 | 1 | 7 | > 600 | 10/10 | 0.022 | 0.064 |
| 2 | 160 | 0 | 1 | 0 | 9 | > 600 | 10/10 | 0.020 | 0.058 |
| 2 | 200 | 0 | 0 | 1 | 9 | > 600 | 10/10 | 0.039 | 0.076 |
| 3 | 40 | 7 | 1 | 0 | 2 | 0.4 | 10/10 | 0.005 | 0.013 |
| 3 | 50 | 2 | 1 | 1 | 6 | > 600 | 10/10 | 0.009 | 0.033 |
| 3 | 60 | 0 | 1 | 1 | 8 | > 600 | 10/10 | 0.014 | 0.033 |
| 3 | 80 | 0 | 0 | 1 | 9 | > 600 | 10/10 | 0.025 | 0.043 |
| 3 | 100 | 0 | 0 | 1 | 9 | > 600 | 10/10 | 0.022 | 0.066 |
m-SGM needs >= 100 s or reaches the limit on 75 of 110 instances (68 time limits). PDO's slowest run on those: 0.076 s; ratio m-SGM/PDO at least 7603 on each, median at least 28571. PDO slowest over all 110: 0.076 s; PDO faster on 110.
