"""Welfare-optimal mixed NE with the strong-duality DP-LCP (one bilinear constraint per player,
Gurobi NonConvex=2) at m >= 10, exact DDs or lazy relaxed DDs.

    python3 experiments/sd_welfare_scale.py <out.csv> exact|lazy|reduced <tl> <threads> 3_10 2_20 ...

reduced = exact DDs after iterated dominance + fixed-first |w| ordering, node-potential bounds,
and a PDO equilibrium as MIP start (its time is included in 'time').

For exact DDs the MIQCP's dual bound is a valid upper bound on the welfare of EVERY mixed NE
(the formulation is exact), so 'bound' certifies optimality gaps.  For lazy DDs the bound is
only for the relaxed game.  Every returned profile is certified with verify.certify."""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "code"))
import csv, glob
from ipgsolve import load_carvalho
from ipgsolve.dd_game import solve_dd_sd
from ipgsolve.relaxed_dd import solve_relaxed_dd
from ipgsolve.verify import certify
from ipgsolve import solve_pdo
import envinfo

out, mode, tl, threads = sys.argv[1], sys.argv[2], float(sys.argv[3]), int(sys.argv[4])
classes = sys.argv[5:]
envinfo.write(out, time_limit=tl, threads=threads, solver=f"solve_dd_sd {mode}", classes=classes)
with open(out, "w", newline="") as fh:
    w = csv.writer(fh)
    w.writerow(["instance", "n", "m", "status", "time", "welfare", "bound", "certified", "max_regret", "arcs", "rounds"])
    for c in classes:
        for f in sorted(glob.glob(f"instances/cnp70/Game_{c}_*.npy"), key=lambda s: int(s.split("_")[-1][:-4])):
            g = load_carvalho(f)
            if mode == "reduced":
                import time as _t
                t0 = _t.perf_counter()
                start = solve_pdo(g, time_limit=tl).profile
                r = solve_dd_sd(g, time_limit=max(1.0, tl - (_t.perf_counter() - t0)), threads=threads,
                                reduce=True, pi_bounds=True, start=start)
                r.time = _t.perf_counter() - t0
                arcs, rounds, bound = r.stats["arcs"], 1, r.stats.get("bound")
            elif mode == "exact":
                r = solve_dd_sd(g, time_limit=tl, threads=threads)
                arcs, rounds, bound = r.stats["arcs"], 1, r.stats.get("bound")
            else:
                r = solve_relaxed_dd(g, width=8, time_limit=tl, formulation="sd", threads=threads)
                h = r.stats["history"]
                arcs, rounds, bound = h[-1]["arcs"] if h else "", len(h), h[-1].get("bound") if h else None
            if r.profile is not None:
                xs = r.profile.means()
                sw = sum(g.payoff(p, xs) for p in range(g.n))
                cr = certify(g, r.profile)
                row = [g.name, g.n, g.dim(0), r.status, f"{r.time:.2f}", f"{sw:.2f}",
                       "" if bound is None else f"{bound:.2f}", cr["ok"], f"{cr['max_regret']:.1e}", arcs, rounds]
            else:
                row = [g.name, g.n, g.dim(0), r.status, f"{r.time:.2f}", "", "" if bound is None else f"{bound:.2f}",
                       "", "", arcs, rounds]
            w.writerow(row); fh.flush(); print(row, flush=True)
envinfo.finish(out)
