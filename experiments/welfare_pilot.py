"""Pilot: how far does the reduced welfare model get with a longer limit?

    python3 experiments/welfare_pilot.py <out.csv> <time_limit> <class> <first> <last>

<class> is a benchmark class (2_40, 3_40: instances/cnp70) or kp<n>_<m> for games from the same
generator (scale_instances.make), e.g. kp2_60.  Reduced model = dominance, ordering, potential bounds
and a PDO start, as in sd_welfare_scale.py 'reduced'.  The solver log goes to stdout, so the run log
holds the incumbent and bound over time; this script also writes them as <out>.trace.csv."""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "code"))
import csv, glob, time
import gurobipy as gp
from gurobipy import GRB
from ipgsolve import load_carvalho, solve_pdo
import ipgsolve.dd_game as DG
from ipgsolve.verify import certify
from scale_instances import make
import envinfo

out, tl, cls, lo, hi = sys.argv[1], float(sys.argv[2]), sys.argv[3], int(sys.argv[4]), int(sys.argv[5])
if cls.startswith("kp"):
    n, m = (int(t) for t in cls[2:].split("_"))
    games = [lambda i=i: make("kp", n, m, 1, i) for i in range(1, 11)][lo:hi]
else:
    files = sorted(glob.glob(f"instances/cnp70/Game_{cls}_*.npy"), key=lambda s: int(s.split("_")[-1][:-4]))[lo:hi]
    games = [lambda f=f: load_carvalho(f) for f in files]
envinfo.write(out, time_limit=tl, solver="reduced DD welfare model, long limit (pilot)")

# record (time, incumbent, bound) once a minute through a callback, without changing solve_dd_sd
EVERY = float(os.environ.get("PILOT_TRACE_EVERY", "60"))
trace, cur = [], [None, 0.0, 0.0]
_optimize = gp.Model.optimize
def _cb(model, where):
    if where == GRB.Callback.MIP:
        t = model.cbGet(GRB.Callback.RUNTIME)
        if t - cur[2] >= EVERY:
            cur[2] = t
            trace.append([cur[0], f"{cur[1] + t:.0f}", model.cbGet(GRB.Callback.MIP_OBJBST), model.cbGet(GRB.Callback.MIP_OBJBND)])
def _opt(self, *a):
    return _optimize(self, _cb) if self.Params.NonConvex == 2 else _optimize(self, *a)
gp.Model.optimize = _opt

with open(out, "w", newline="") as fh:
    w = csv.writer(fh)
    w.writerow(["instance", "n", "m", "status", "time", "welfare", "bound", "gap", "certified", "max_regret", "pdo_welfare", "arcs"])
    for mk in games:
        g = mk()
        t0 = time.perf_counter()
        a = solve_pdo(g, time_limit=tl)
        cur[0], cur[1], cur[2] = g.name, time.perf_counter() - t0, 0.0
        r = DG.solve_dd_sd(g, time_limit=max(1.0, tl - (time.perf_counter() - t0)), reduce=True, pi_bounds=True, start=a.profile)
        t = time.perf_counter() - t0
        c = certify(g, r.profile)
        sw = sum(g.expected_payoff(p, r.profile) for p in range(g.n)); b = r.stats["bound"]
        row = [g.name, g.n, g.dim(0), r.status, f"{t:.1f}", f"{sw:.2f}", f"{b:.2f}", f"{(b - sw) / abs(b):.4f}", c["ok"], f"{c['max_regret']:.1e}",
               f"{sum(g.expected_payoff(p, a.profile) for p in range(g.n)):.2f}", sum(r.stats["arcs"])]
        w.writerow(row); fh.flush(); print(row, flush=True)
        with open(out + ".trace.csv", "w", newline="") as th:
            tw = csv.writer(th); tw.writerow(["instance", "seconds", "incumbent", "bound"]); tw.writerows(trace)
envinfo.finish(out)
