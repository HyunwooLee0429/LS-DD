"""Benchmark: python bench/run_bench.py <solver> <glob> <out.csv> [time_limit]"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "code"))
import csv, glob, sys, time, traceback
import numpy as np
from ipgsolve import load_carvalho
from ipgsolve.verify import certify

solver, pattern, out = sys.argv[1], sys.argv[2], sys.argv[3]
tl = float(sys.argv[4]) if len(sys.argv) > 4 else 300.0
if solver == "pdo":
    from ipgsolve import solve_pdo as solve
elif solver == "cnp":
    from ipgsolve.cnp import solve_cnp as solve
elif solver == "dd":
    from ipgsolve.dd_game import solve_dd as solve
else:
    raise SystemExit("unknown solver")

# untimed warm-up: the first oracle build in a process pays ~0.15 s of lazy imports
# (gurobipy matrix API, scipy.sparse); without this it is charged to the first instance
from ipgsolve.game import knapsack_game as _kg
solve(_kg(2, 5, 1, 10, 0), time_limit=10)
from ipgsolve.lemke_nb import warmup as _warm_lemke
_warm_lemke()          # the 2x5 game may be solved without a single Lemke call
files = sorted(glob.glob(pattern), key=lambda f: (int(f.split("_")[-3]), int(f.split("_")[-2]), int(f.split("_")[-1].split(".")[0])))
import envinfo
envinfo.write(out, time_limit=tl, solver=solver)
with open(out, "w", newline="") as fh:
    w = csv.writer(fh)
    w.writerow(["instance", "n", "m", "status", "time", "iters", "certified", "max_regret", "support", "welfare"])
    for f in files:
        g = load_carvalho(f)
        try:
            r = solve(g, time_limit=tl)
            if r.profile is not None:
                c = certify(g, r.profile)
                xs = r.profile.means()
                sw = sum(g.expected_payoff(p, r.profile) for p in range(g.n))
                row = [g.name, g.n, g.dim(0), r.status, f"{r.time:.4f}", r.iters, c["ok"], f"{c['max_regret']:.2e}", r.profile.support_sizes(), f"{sw:.2f}"]
            else:
                row = [g.name, g.n, g.dim(0), r.status, f"{r.time:.4f}", r.iters, "", "", "", ""]
        except Exception as e:
            row = [g.name, g.n, g.dim(0), "error:" + type(e).__name__ + ":" + str(e)[:60], "", "", "", "", "", ""]
        w.writerow(row); fh.flush()
        print(row, flush=True)
envinfo.finish(out)
