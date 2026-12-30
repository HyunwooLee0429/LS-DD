"""How often does PDO leave the exact path?  Records, per instance, how each restricted game was
solved (warm Lemke, cold Lemke, exact pivoting, MIP, or an inexact first-order step).

    python3 experiments/pdo_solve_paths.py <out.csv> <time_limit>

Instances: the 70 CnP instances and the 120 scaling instances (scale_instances.py)."""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "code"))
import csv, glob, json
from ipgsolve import load_carvalho, solve_pdo
from ipgsolve.verify import certify
from scale_instances import configs, make
import envinfo

out, tl = sys.argv[1], float(sys.argv[2])
envinfo.write(out, time_limit=tl, solver="PDO (compiled Lemke), solve-path statistics")
from ipgsolve.game import knapsack_game
solve_pdo(knapsack_game(2, 5, 1, 10, 0), time_limit=10)          # untimed warm-up
from ipgsolve.lemke_nb import warmup; warmup()                   # ... and load the compiled Lemke
games = [lambda f=f: load_carvalho(f) for f in sorted(glob.glob("instances/cnp70/*.npy"))]
games += [lambda c=c: make(*c) for c in configs("all")]
METHODS = ["warm", "cold", "lemke_perturbed+linsolve", "lemke_perturbed_retry", "lemke_perturbed+polish",
           "lemke", "lemke_exact", "lemke+polish", "mip", "inexact_fo"]
with open(out, "w", newline="") as fh:
    w = csv.writer(fh)
    w.writerow(["instance", "n", "m", "status", "time", "iters", "certified", "restricted_solves"] + METHODS)
    for mk in games:
        g = mk()
        r = solve_pdo(g, time_limit=tl)
        ok = certify(g, r.profile)["ok"] if r.status == "NE" else ""
        counts = [r.stats.get(k, 0) for k in METHODS]
        row = [g.name, g.n, g.dim(0), r.status, f"{r.time:.3f}", r.iters, ok, sum(counts)] + counts
        w.writerow(row); fh.flush(); print(row, flush=True)
envinfo.finish(out)
