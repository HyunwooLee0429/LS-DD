"""Recorded evidence for the small side claims of the paper (one CSV per check, in results/local).

    python3 experiments/small_checks.py enum|bigm|lemke

enum   exhaustive-strategy welfare MIP (one SOS1 pair per pure strategy) against the decision-diagram
       model, on the 5-7 item games and on the 3-player 10-item benchmark class (300 s).
bigm   per-arc big-M complementarity (dd_game.solve_dd) against the strong-duality constraint
       (dd_game.solve_dd_sd) on the 5-7 item games (120 s).
lemke  compiled revised Lemke (lemke_nb) against the dense tableau (lemke.lemke_from_basis) on the
       restricted games of real PDO runs: same pivot count and final basis?  time per call?"""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "code")); sys.path.insert(0, os.path.join(HERE, "..", "tests"))
import csv, glob, time
import numpy as np
from ipgsolve import load_carvalho, solve_pdo
import envinfo

what = sys.argv[1]
out = f"results/local/check_{what}.csv"
envinfo.write(out, solver=f"small_checks {what}")
KC = "instances/knapsack_carvalho"

if what == "enum":
    from test_welfare_bruteforce import welfare_mip
    from ipgsolve.dd_game import solve_dd_sd
    files = []
    for c in ("2_5", "3_5", "2_7", "3_7"):
        files += sorted(glob.glob(f"{KC}/Game_{c}_*.npy"))[:10]
    files += sorted(glob.glob("instances/cnp70/Game_3_10_*.npy"))
    with open(out, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["instance", "n", "m", "strategies", "enum_proven", "enum_time", "enum_welfare", "dd_arcs", "dd_proven",
                    "dd_time", "dd_welfare", "agree"])
        for f in files:
            g = load_carvalho(f)
            t0 = time.perf_counter()
            try:
                ok, wm, N = welfare_mip(g, tl=300)
            except Exception:                       # no incumbent within the limit
                ok, wm, N = False, float("nan"), ""
            te = time.perf_counter() - t0
            r = solve_dd_sd(g, time_limit=300)
            wd = r.stats["welfare_claimed"]
            agree = "" if not (ok and r.stats["milp_status"] == 0) else abs(wm - wd) <= 1e-6 * max(1, abs(wm))
            row = [g.name, g.n, g.dim(0), N, ok, f"{te:.2f}", f"{wm:.2f}", sum(r.stats["arcs"]),
                   r.stats["milp_status"] == 0, f"{r.time:.3f}", f"{wd:.2f}", agree]
            w.writerow(row); fh.flush(); print(row, flush=True)

elif what == "bigm":
    from ipgsolve.dd_game import solve_dd, solve_dd_sd
    with open(out, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["instance", "n", "m", "bigm_proven", "bigm_time", "bigm_welfare", "sd_proven", "sd_time", "sd_welfare"])
        for c in ("2_5", "3_5", "2_7", "3_7"):
            for f in sorted(glob.glob(f"{KC}/Game_{c}_*.npy"))[:10]:
                g = load_carvalho(f)
                a = solve_dd(g, time_limit=120)
                b = solve_dd_sd(g, time_limit=120)
                row = [g.name, g.n, g.dim(0), a.stats["milp_status"] == 0, f"{a.time:.3f}",
                       "" if a.stats.get("welfare_claimed") is None else f"{a.stats['welfare_claimed']:.2f}",
                       b.stats["milp_status"] == 0, f"{b.time:.3f}", f"{b.stats['welfare_claimed']:.2f}"]
                w.writerow(row); fh.flush(); print(row, flush=True)

elif what == "lemke":
    import ipgsolve.lemke_nb as NB
    from ipgsolve.lemke import lemke_from_basis, RayTermination
    from scale_instances import make
    orig = NB.lemke_nb
    rows = []

    def run(f, M, q, zb, mp):
        t0 = time.perf_counter()
        try:
            z, piv, zbf = f(M, q, zb, max_pivots=mp); res = ("ok", piv, tuple(bool(b) for b in zbf))
        except RayTermination: res = ("ray",)
        except np.linalg.LinAlgError: res = ("singular",)
        except RuntimeError: res = ("limit",)
        return res, time.perf_counter() - t0

    def wrapped(M, q, zbasic, max_pivots=None, tol=1e-11, refactor=200):
        a, ta = run(orig, M, q, zbasic, max_pivots)
        if len(q) <= 260:
            b, tb = run(lemke_from_basis, M, q, zbasic, max_pivots)
            rows.append([cur, "warm" if np.asarray(zbasic).any() else "cold", len(q), a[0], a[1] if a[0] == "ok" else "",
                         b[0], b[1] if b[0] == "ok" else "", a == b, f"{ta:.6f}", f"{tb:.6f}"])
            print(rows[-1], flush=True)                    # after both timed calls
        return orig(M, q, zbasic, max_pivots=max_pivots, tol=tol, refactor=refactor)

    solve_pdo(make("kp", 2, 50, 1, 1), time_limit=10)       # compile before timing
    NB.lemke_nb = wrapped
    for cfg in [("kp", 2, 200, 1, i) for i in (1, 2, 3)] + [("kp", 2, 400, 1, i) for i in (1, 2)] + \
               [("kp", 3, 200, 1, i) for i in (1, 2)] + [("kp", 5, 100, 1, i) for i in (1, 2, 3)] + \
               [("kp", 10, 50, 1, i) for i in (1, 2, 3)]:
        g = make(*cfg); cur = g.name
        solve_pdo(g, time_limit=120)
    with open(out, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["instance", "start", "N", "compiled", "compiled_pivots", "tableau", "tableau_pivots", "identical",
                    "compiled_time", "tableau_time"])
        w.writerows(rows)
envinfo.finish(out)
