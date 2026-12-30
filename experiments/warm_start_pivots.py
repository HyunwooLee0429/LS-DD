"""Pivots and time with and without the warm start, on the instances quoted in the paper.
    python3 experiments/warm_start_pivots.py <out.csv>"""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "code"))
import csv
from ipgsolve import solve_pdo
from ipgsolve.lemke_nb import warmup
from scale_instances import make
import envinfo
out = sys.argv[1]
envinfo.write(out, time_limit=300.0, solver="PDO cold vs warm Lemke")
warmup()
with open(out, "w", newline="") as fh:
    w = csv.writer(fh); w.writerow(["instance", "warm", "status", "time", "iters", "pivots", "restricted_solves"])
    for cfg in [("kp", 2, 400, 1, 7), ("kp", 2, 400, 1, 10), ("kp", 10, 50, 1, 1), ("kp", 10, 50, 1, 2)]:
        for warm in (False, True):
            g = make(*cfg); r = solve_pdo(g, time_limit=300.0, warm=warm)
            solves = sum(v for k, v in r.stats.items() if k in ("warm", "cold", "lemke_perturbed+linsolve", "lemke_perturbed_retry", "lemke_perturbed+polish", "lemke", "lemke_exact", "lemke+polish", "mip", "inexact_fo"))
            row = [g.name, warm, r.status, f"{r.time:.2f}", r.iters, r.stats["pivots"], solves]
            w.writerow(row); fh.flush(); print(row, flush=True)
envinfo.finish(out)
