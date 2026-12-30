"""Independent check of the welfare-optimal mixed NE on small games.

With every feasible point of X_p enumerated, the IPG IS the finite polymatrix game on the full
strategy sets. Its welfare-maximal equilibrium is found by a formulation that shares nothing with
the decision-diagram model: the complementarity MIP over all pure strategies (one SOS1 pair per
strategy, welfare sum_p v_p). The optimum must equal the DD strong-duality model's optimum, with and
without reductions."""
import glob, itertools, os, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "code"))
import numpy as np
import gurobipy as gp
from gurobipy import GRB
from ipgsolve import load_carvalho, solve_pdo
from ipgsolve.lemke import polymatrix_payoffs
from ipgsolve.oracle import env
from ipgsolve.dd_game import solve_dd_sd


def all_points(g, p):
    return [np.array(b) for b in itertools.product((0.0, 1.0), repeat=g.dim(p)) if g.is_feasible(p, np.array(b))]


def welfare_mip(g, tl=600):
    S = [all_points(g, p) for p in range(g.n)]
    a, P = polymatrix_payoffs(g, S)
    n = g.n
    m = gp.Model(env=env()); m.Params.Threads = 1; m.Params.TimeLimit = tl
    m.Params.MIPGap = 1e-9; m.Params.FeasibilityTol = 1e-9; m.Params.IntFeasTol = 1e-9
    lam = [m.addMVar(len(S[p]), lb=0.0, ub=1.0) for p in range(n)]
    v = m.addMVar(n, lb=-GRB.INFINITY)
    for p in range(n):
        u = a[p] + sum(P[p][k] @ lam[k] for k in range(n) if k != p)
        sl = m.addMVar(len(S[p]), lb=0.0)
        m.addConstr(lam[p].sum() == 1); m.addConstr(v[p] - u == sl)
        for s in range(len(S[p])):
            m.addSOS(GRB.SOS_TYPE1, [lam[p][s].item(), sl[s].item()])
    m.setObjective(v.sum(), GRB.MAXIMIZE)
    m.optimize()
    return m.Status == GRB.OPTIMAL, m.ObjVal, sum(len(x) for x in S)


if __name__ == "__main__":
    here = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "instances", "knapsack_carvalho")
    files = []
    for c in ("2_5", "3_5", "2_7", "3_7"):
        files += sorted(glob.glob(os.path.join(here, f"Game_{c}_*.npy")))[:10]
    bad = checked = 0
    for f in files:
        g = load_carvalho(f)
        ok, w_mip, N = welfare_mip(g)
        a = solve_dd_sd(g, time_limit=600)
        b = solve_dd_sd(g, time_limit=600, reduce=True, pi_bounds=True, start=solve_pdo(g).profile)
        if not ok or a.stats["milp_status"] != 0 or b.stats["milp_status"] != 0:
            print(g.name, "not all proven", ok, a.stats["milp_status"], b.stats["milp_status"]); continue
        wa, wb = a.stats["welfare_claimed"], b.stats["welfare_claimed"]
        same = abs(w_mip - wa) <= 1e-6 * max(1, abs(w_mip)) and abs(w_mip - wb) <= 1e-6 * max(1, abs(w_mip))
        bad += not same; checked += 1
        if not same:
            print("MISMATCH", g.name, w_mip, wa, wb)
    print(f"{checked} instances: brute-force MIP optimum = DD optimum (plain and reduced) on {checked - bad}; mismatches {bad}")
    assert bad == 0
