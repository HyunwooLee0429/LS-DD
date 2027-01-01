# Independent samples in Section 7 and Appendix D (EC.4)

These files reproduce the additional comparisons and the lower bound on the frequency of distinct equilibrium welfare. Keep this directory separate from the original experiments. The earlier study uses different machines and budgets.

## Verify without Gurobi

Run from this directory using Python 3.12 or later with NumPy. Use normal Python mode with assertions enabled.

    python3 check.py

The program regenerates the 550 unique signed knapsack games, checks the input hashes of all 1,350 records and counts certified profiles within the recorded limit. For the SGM variants the stored certification flags, times and maximum regrets are used. Their complete strategies are not stored in this extract. A numerical check is different from the exact welfare checks below.

For welfare, the program checks all supplied rational probabilities, support feasibility, exact best responses and welfare. It uses an integer dynamic program after scaling the rational rewards by their common denominator. The program retains each attainable signed weight until the final feasibility check. This avoids assuming weights are nonnegative. The rational checks establish attainability. They do not certify a global bound.

## Results

See expected.txt for the per-class counts. With 600 seconds on each of 250 games, L-SGM (full) found 250 certified equilibria, m-SGM 216 and SGM 211. A late return counts as unsuccessful. The SGM worker clock includes process startup and initial strategies. L-SGM uses its solver clock after loading and compilation. Interpret counts at the stated budget, not small timing differences. ZERO was omitted from this additional comparison because its Linux driver and PATH setup were unavailable.

A separate 300 games have two welfare tasks each. Each uses up to 300 seconds of initialization and a separate 1,800-second optimization limit per direction. The 597 initial rational checks and two additional reconstructions give 599 matching profiles. For the latter, the support cutoff changed from 1e-8 to 2e-8 before solving the same indifference equations. See replay for the weights, hashes and thresholds. The zero-regret and absolute welfare tests were unchanged. Row 6736 (3 players, 20 items, index 67, minimization) failed the 1e-5 welfare agreement check and remains excluded. Of 299 complete pairs, 80 + 83 + 92 = 255 have different exact welfare. Count these as a lower bound over the full 300 games. A tie does not establish uniqueness.

## Repeat solver calls

The Owl study used Python 3.12.12, NumPy 2.5.5 and Gurobi 12.0.3, with one thread per run. Use Git and a Gurobi license without model size limits for the full sample. The requirements pin the solver and NumPy versions recorded on Owl and the SciPy, Numba and llvmlite versions tested for local replay. From this directory on Linux or macOS run

    python3.12 -m venv .venv
    . .venv/bin/activate
    python -m pip install -r requirements.txt

The patched SGM programs and their license are in arc/vendor. The frozen order in arc/plan.jsonl uses zero-based row IDs. Only the compare group excluding zero and the range group belong to this extract. To list those IDs and rerun a chosen ID in a fresh directory use

    python3 -c 'import json; print([i for i,j in enumerate(map(json.loads,open("arc/plan.jsonl"))) if j[0] in ("compare","range") and j[4]!="zero"])'
    export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMBA_NUM_THREADS=1 BLIS_NUM_THREADS=1
    python3 arc/task.py 67 fresh/67

Row 67 is a small L-SGM example. Use 232 for m-SGM, 126 for SGM, 42 for maximization and 195 for minimization. Replace 67 in both places with the selected ID. Compare the job and input hash in `fresh/67/result.json` with `runs/67.json`. Timings and solutions can vary by machine. For all rows, after exporting the thread settings above, run

    for file in runs/*.json; do
        id=$(basename "$file" .json)
        test -f "fresh/$id/result.json" && continue
        python3 arc/task.py "$id" "fresh/$id" || break
    done

The loop skips completed runs. If an attempt is interrupted, move that incomplete directory aside before resuming. Never use a previous attempt directory. The larger plan also lists experiments outside this paper extract. The job scripts for the full study are not required. See arc/task.py and check.py for the generator and seed mapping. The main records in runs use the original row IDs. The archived source was based on Optimization-and-Game-Theory revision 86076393b5a965a1c26a691a66e6049fb7ebe2a0. The replay driver is restricted to the paper rows and refuses existing output directories. The original task numbers are preserved. The independent check.py and this guide were added for the paper.
