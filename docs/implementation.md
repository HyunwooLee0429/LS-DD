# LS-DD implementation and replication guide

LS-DD combines L-SGM and an exact decision-diagram formulation. L-SGM is the Lemke-based implementation of Carvalho, Lodi and Pedroso's sampled generation method (SGM). Its contribution is the warm-started solver for restricted polymatrix games. The paper's numerical acceptance test is maximum unilateral regret at most 1e-6 in the original game together with feasible support and valid probabilities. An accepted profile can be suboptimal for either welfare objective.

This guide complements the online supplement of the paper. The archived identifier `pdo` means L-SGM. File names below are relative to the repository root.

## Reproduce the paired welfare study

For a solver-independent replay, install NumPy and run the first command from the package root. For fresh optimization, use a separate copy to preserve the recorded files, install `requirements.txt` and Numba, and configure a Gurobi license that supports the model sizes. The recorded environment used Python 3.12.12, NumPy 2.5.3 and Gurobi 12.0.3 on macOS 15.5 arm64. Use one BLAS thread per worker where supported.

```sh
python3 experiments/check_endpoints.py
python3 tests/test_endpoints_restart.py
python3 experiments/endpoints.py 8 300
python3 experiments/check_endpoints.py
```

The optimization command writes to `results/endpoints/`. Its 60 jobs cover IDs 0 through 9 in each of `Game_3_10`, `Game_2_20` and `Game_3_20` in `instances/cnp70/`, in both directions. Each job runs L-SGM, checks its start and passes the profile to the reduced model. Each optimizer invocation has a separate 300-second limit after the initialization and one solver thread. Eight workers may run concurrently. This budget differs from the original maximization study, which deducted initialization time. Timed incumbents and runtimes can vary.

- `environment.json` gives the machine environment. Each game/direction JSON records the input SHA-256, L-SGM profile, time, each attempt, solver status, dual bound, objective, recomputed welfare, probabilities, strategies and per-player checks. The harness keeps both attempts if it retries. A failure or missing bound, failed check, objective discrepancy above 1e-5 or bound inconsistent with the start or incumbent triggers a retry with presolve disabled. All 60 archived first attempts passed. This safeguard cannot detect every erroneous solver bound.
- `paired.csv` is generated from the JSON. `max_bound` is an upper bound and `min_bound` is a lower bound subject to numerical solver tolerances. Status 2 is OPTIMAL and 9 is TIME_LIMIT. An incumbent at a time limit demonstrates attainable welfare. The true range is at least the verified difference. A numerical upper bound on the range is the maximizing upper bound minus the minimizing lower bound. Times in the CSV are optimizer seconds. The JSON also records start and model times.
- `check_endpoints.py` uses only the standard library and NumPy. It reads the eight arrays directly, checks the input hashes, tests distributions and binary feasibility and recomputes original-game best responses for the stored profiles and starts. It does not use the production reader, payoff routine, DD, dominance, solver or generated strategy pools. Regrets in the CSV are nonnegative maxima on the numerical profiles.
- The checker also reconstructs rational probabilities. It fixes weights at most 1e-8 to zero, imposes normalization and indifference on retained strategies and uses rational row reduction. For any free coordinate it tries a nearby fraction with denominator at most one million. This is a candidate generator. The checker then tests every equality, nonnegativity, feasibility and zero regret exactly. Failure to reconstruct a new run requires investigation. It is insufficient evidence of infeasibility.
- To maximize an item reward vector over the original single knapsack row, enumerate subsets of each half. Sort right subsets by weight and compute prefix maxima. Every left subset permits exactly a prefix of the sorted list, even with negative weights. Binary search finds its end. Taking the largest sum of left payoff and feasible prefix maximum checks all deviations. Rational weights and integer data make this calculation exact.
- `rational.json` lists the exact probabilities flattened in player and support order from each corresponding JSON, including zeros. Exact welfare values and absolute differences also appear in `paired.csv`. Replaying verifies existence of the equilibria. Global optimality still relies on Gurobi. Of the 24 distinct pairs, 18 have both extrema closed and six have only the maximum closed. In six other games the reconstructed values coincide. Equal welfare does not establish uniqueness.

## Game data and best responses

For player p, `code/ipgsolve/game.py` stores c, A, b, lower and upper bounds, integrality masks and matrices Q[p][k] with opponent k indexing rows. At opponent means the item rewards are c[p] plus the sum of Q[p][k] transposed times mean[k] for k different from p. For lot sizing, subtract half the player's own quadratic form before averaging payoffs over the support. Lot sizing has continuous variables, outside the finite convergence argument and binary DD study.

`experiments/scale_instances.py` uses seed 1000n + 10m + i, i from 1 to 10. Single-row draws use profits in [-50,50), diagonal interactions and weights in [-100,100), all integer. Capacity is i/11 times the row sum truncated toward zero. Multiple rows use a fresh generator with seed increased by 10000 and capacities rounded down. Historical benchmark files are read directly, independent of that generator.

`oracle.py` keeps one Gurobi model per player and updates the objective. Relative MIP gap is zero. Absolute gap, feasibility and integrality tolerances are 1e-9. Integer coordinates are rounded. Stable strategy keys use nine decimal places.

## L-SGM

1. `double_oracle.solve_pdo` initializes with each player's best response to zero opponents and up to three Gauss-Seidel sweeps. Strictly improving moves are stored. A sweep without improvement beyond tolerance returns a pure candidate. `lemke.PayoffCache` extends pairwise matrices and caches opponent products.
2. Solve the active game. Price inactive generated strategies at the current probabilities. Reactivate those beating the player's expected payoff by more than 1e-6, repeating up to 10000 inner passes. New strategies enter active. After an outer update, probability at most 1e-12 for more than two consecutive rounds deactivates a strategy. The generated pool retains it.
3. Compute an original-game best response for each player. Return at maximum regret at most 1e-6. Otherwise add each new profitable response. On a time limit or stall with no new response, retain the best profile seen. Time checks between iterations allow overruns. Always inspect the independent check and run status.
4. Under exact full restricted solves and best responses with all generated strategies retained, a strictly profitable deviation is new. Finiteness then gives SGM's termination argument. Numerical failures, inner caps, approximate steps or a continuous strategy space can invalidate the hypotheses.

### Complementary bases

`lemke.polymatrix_lcp` repeats the negated own payoff across every diagonal block row and negates pairwise payoffs elsewhere. Subtract each block minimum, add one, then divide by the largest absolute entry of the whole matrix. With E assigning strategy rows to players, variables are z = (probabilities, costs) and slacks are w = (B probabilities − E costs, Eᵀ probabilities − 1).

For additions to a solved unperturbed basis, new probabilities are zero and new slacks are basic. On old rows and columns B' = αB + E C Eᵀ. Old probabilities still normalize and the new cost vector is αv + C1. Old strategy slacks are scaled by α. A new slack is negative precisely for a better response. Deleting slack-basic strategies can be reversed by adding their slacks, provided the remaining basis solves the smaller game. Removing a basic probability, even a zero one, can leave a singular matrix.

`WarmPolymatrix` maps stable keys to basic labels. A missing key defaults to a basic slack. A successful primary step stores the pivot labels from the perturbed problem. Polishing may change the profile. A small-game fallback can infer labels from positive support, which need not give a nonsingular basis. An inexact step clears labels. Reactivation is an addition relative to the immediately preceding active game only if no other strategies disappear and the basis meets the lemma's hypotheses.

### Pivoting and fallbacks

The primary routine replaces the probability part of q by 1e-7 times independent uniform draws from a seed-0 stream. With basis matrix H in [I, −M], `lemke_nb.py` and `lemke_revised` use d = H1. The dense `lemke_from_basis` inserts the column −1 in the starting tableau. In principal-pivot coordinates the initial lexicographic perturbation columns are H inverse. An identity-start implementation using different tie columns need not give the same path. A positive cover in original coordinates is guaranteed for the cold identity start. There is no such guarantee for a warm restart.

The compiled revised loop maintains the inverse and basic values, skips zero updates, and refactorizes every 200 pivots. The initial row has minimum basic value. Subsequent positive pivot candidates must exceed 1e-11. Ratio ties use 1e-12 times the larger of one and the absolute minimum ratio, then successive inverse columns. With N equal to strategy count plus player count the primary caps are 20N + 1000 warm and 60N + 2000 cold. A ray, tiny pivot, singularity or cap can end an attempt.

For support weights above 1e-12 solve the indifference and normalization equations on unperturbed payoffs by dense linear algebra. An LP can impose off-support inequalities if necessary. Primary acceptance uses restricted regret at most 1e-9 times the larger of one and the maximum absolute own payoff. A failed warm attempt retries from identity. At most 150 strategies trigger the additional cold chain, with perturbations 1e-7, 1e-6, 1e-5, 1e-8 using seeds 0 through 3, then unperturbed pivoting, integer Bareiss pivots for integral data, support polishing or an SOS1 MIP as needed. The large-game fallback averages the last half of 3000 optimistic multiplicative-weights steps, with step size 2 divided by the maximum of 1e-9 and the sum of the maximum absolute pairwise and own entries.

`results/local/warm_start_pivots.csv` contains four warm/cold comparisons. Counts are solver-reported pivots and omit failed attempts that return no count. `check_lemke.csv` records 1308 of 1309 calls matching on outcome, pivot count and final labels. These are empirical comparisons.

## Decision diagrams and welfare

`dd.py` constructs exact diagrams when width is unrestricted. Top-down completion bounds eliminate impossible states. Rows that cannot bind are canonicalized. The bottom-up pass discards dead nodes and merges states with the same labeled children. `reduce.py` bounds each reward over the current box of means. A strictly negative upper reward and a nonnegative resource column force zero. A strictly positive lower reward and a nonpositive column force one. Repeat until stable or 100 passes, put fixed items first and order free ones by decreasing column 1-norm.

`dd_game.solve_dd_sd` builds sparse incidence and item-selector matrices. Unit arc flows project to means. Each tail potential exceeds or equals the head potential plus arc reward, with the sink fixed at zero. Bound node values by longest suffix paths under the lower and upper arc rewards. For each player constrain the root value to be at most the payoff at the means. Maximize (`SW`) or minimize (`minSW`) the sum of root values, with NonConvex=2, FeasibilityTol=1e-9, MIPGap=1e-9 and one thread. Other objective strings retain the legacy feasibility mode.

The start uses probability-weighted support paths, means and longest-path potentials if every positive support strategy is represented. Clip negative flow to zero, follow largest residual arcs, and subtract the path bottleneck. Stop at residual root flow or bottleneck at most 1e-10 and renormalize extracted paths. Verify the resulting profile in the original game. Bounds for relaxed diagrams need separate justification.

## Baselines and evidence

The usual `verify.certify` checks probability sums to 1e-9, nonnegativity to 1e-12 and support feasibility to 1e-7 above weight 1e-12. It enumerates binary deviations through 16 variables and otherwise builds fresh optimization models. It shares the game reader with the solver. For ZERO means, `decompose_mean` minimizes total positive and negative residuals in a convex combination by primal simplex. Price another column if the best row-dual reward plus the convexity dual exceeds 1e-12. Stop at distance at most 1e-9 or no improving column. Repeated columns, nonoptimal LP status or the 20000-iteration cap are safeguards, not proofs of separation. Inspect residuals and termination reasons. Checks concern the reconstructed mixture.

- [SGM and m-SGM](../tools/sgm/README.md) use commit 691b659, one thread, configurable time limits and a compatible linear-constraint call. The wall clock includes initialization. A new process per game gets a 60-second grace period.
- [ZERO](../tools/zero/README.md) uses 1edb652d with fixes for KKT bound-row dimensions and cut-pool width. The patch also contains build and diagnostic changes. ZERO times equilibrium computation after construction. The driver uses deviation tolerance 3e-4. Its found counts and the common 1e-6 checks differ.
- L-SGM's main timing includes model construction, after untimed warm-up. Verification runs separately. See `results/local/*.csv.env.json` for commands, versions and concurrent load. Reruns and aggregation are described in `experiments/summarize_local.py` and `experiments/accounting.py`.

| Study | Inputs under results/local | Driver |
|---|---|---|
| Benchmark and ladder | pdo_cnp70, zero_*, sgm_*, ladder_* | run_bench, zero_bench, sgm_bench, scale |
| Larger games and diagnostics | scale_pdo_*_numba, pdo_solve_paths, warm_start_pivots, pdo_ablation | scale, pdo_solve_paths, warm_start_pivots, pdo_ablation |
| Welfare maximization | sd_exact_welfare, sd_reduced_welfare | sd_welfare_scale |
| Full normal form, big M and pivot checks | check_enum, check_bigm, check_lemke | small_checks |
| Lot sizing | *_lotsizing | run_bench, sgm_bench |
| Selection and longer runs | esgm_wm_*, hybrid_welfare_*, pilot_* | esgm_bench, hybrid_welfare, welfare_pilot |

The older one-hour pilot maximized welfare on larger games. Its Game_2_40_2 incumbent failed the 1e-6 check. It is separate from the paired 30-game study.
