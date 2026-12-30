"""Scaling study on larger knapsack games (same generator as Carvalho et al.,
more players / items / constraints).  python bench/scale.py <solver> <out.csv> [tl]"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "code"))
import csv, sys, time
import numpy as np
from ipgsolve.game import Game, knapsack_game
from ipgsolve.verify import certify
from scale_instances import configs as configs_for, make
import envinfo

solver, out = sys.argv[1], sys.argv[2]
tl = float(sys.argv[3]) if len(sys.argv) > 3 else 300.0
if solver == "pdo":
    from ipgsolve import solve_pdo as solve
elif solver == "cnp":
    from ipgsolve.cnp import solve_cnp as solve


# untimed warm-up: the first oracle build in a process pays ~0.15 s of lazy imports
# (gurobipy matrix API, scipy.sparse); without this it is charged to the first instance
from ipgsolve.game import knapsack_game as _kg
solve(_kg(2, 5, 1, 10, 0), time_limit=10)
from ipgsolve.lemke_nb import warmup as _warm_lemke
_warm_lemke()          # the 2x5 game may be solved without a single Lemke call
PART = sys.argv[4] if len(sys.argv) > 4 else "all"
configs = configs_for(PART)
envinfo.write(out, time_limit=tl, solver=solver, part=PART)

with open(out, "w", newline="") as fh:
    w = csv.writer(fh)
    w.writerow(["family", "n", "m", "r", "ins", "status", "time", "iters", "certified", "max_regret", "support", "sample"])
    for fam, n, m, r, ins in configs:
        g = make(fam, n, m, r, ins)
        try:
            res = solve(g, time_limit=tl)
            if res.profile is not None:
                c = certify(g, res.profile)
                row = [fam, n, m, r, ins, res.status, f"{res.time:.3f}", res.iters, c["ok"], f"{c['max_regret']:.1e}",
                       res.profile.support_sizes(), res.stats.get("sample_sizes", "")]
            else:
                row = [fam, n, m, r, ins, res.status, f"{res.time:.3f}", res.iters, "", "", "", ""]
        except Exception as e:
            row = [fam, n, m, r, ins, "error:" + str(e)[:80], "", "", "", "", "", ""]
        w.writerow(row); fh.flush(); print(row, flush=True)
envinfo.finish(out)
