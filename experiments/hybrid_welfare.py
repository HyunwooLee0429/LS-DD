"""Welfare model started from the better of two equilibria: PDO's, and the best one that our
implementation of eSGM-WM finds in a short budget.

    python3 experiments/hybrid_welfare.py <out.csv> <time_limit> <esgm_budget> <class> <first> <last>

The total time limit covers PDO, eSGM-WM and the reduced decision-diagram model.  eSGM-WM gives no
bound; the diagram model's dual bound is valid whatever the start."""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "code"))
import csv, glob, time
from ipgsolve import load_carvalho, solve_pdo
from ipgsolve.dd_game import solve_dd_sd
from ipgsolve.esgm import solve_esgm
from ipgsolve.verify import certify
import envinfo

out, tl, budget, cls, lo, hi = sys.argv[1], float(sys.argv[2]), float(sys.argv[3]), sys.argv[4], int(sys.argv[5]), int(sys.argv[6])
envinfo.write(out, time_limit=tl, solver="PDO + eSGM-WM start + reduced DD welfare model", esgm_budget=budget)
with open(out, "w", newline="") as fh:
    w = csv.writer(fh)
    w.writerow(["instance", "n", "m", "status", "time", "welfare", "bound", "certified", "max_regret", "pdo_welfare",
                "esgm_welfare", "start", "start_accepted"])
    files = sorted(glob.glob(f"instances/cnp70/Game_{cls}_*.npy"), key=lambda s: int(s.split("_")[-1][:-4]))[lo:hi]
    for f in files:
        g = load_carvalho(f)
        t0 = time.perf_counter()
        welf = lambda prof: sum(g.expected_payoff(p, prof) for p in range(g.n))
        a = solve_pdo(g, time_limit=tl)
        e = solve_esgm(g, time_limit=budget, welfare=True)
        wa, we = welf(a.profile), (welf(e.profile) if e.profile is not None else float("-inf"))
        start, which = (e.profile, "esgm") if we > wa + 1e-9 else (a.profile, "pdo")
        r = solve_dd_sd(g, time_limit=max(1.0, tl - (time.perf_counter() - t0)), reduce=True, pi_bounds=True, start=start)
        t = time.perf_counter() - t0
        c = certify(g, r.profile) if r.profile is not None else None
        row = [g.name, g.n, g.dim(0), r.status, f"{t:.2f}", f"{welf(r.profile):.2f}" if c else "", f"{r.stats['bound']:.2f}" if r.stats.get("bound") is not None else "",
               c["ok"] if c else "", f"{c['max_regret']:.1e}" if c else "", f"{wa:.2f}", "" if e.profile is None else f"{we:.2f}", which, r.stats.get("started")]
        w.writerow(row); fh.flush(); print(row, flush=True)
envinfo.finish(out)
