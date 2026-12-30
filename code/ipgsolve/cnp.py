"""Cut-and-Play (Carvalho, Dragotto, Lodi, Sankaranarayanan, OR 2025) re-implemented
in the same framework as PDO, for same-machine comparisons.

Outer approximation of each conv(X_p), starting from the LP relaxation.  The
polyhedrally-approximated game is solved as an LCP (KKT of every player's LP)
with Gurobi (SOS1 complementarity), i.e. the paper's 'CnP-MIP' variant with a
feasibility objective ('F'), or with a social-welfare objective ('Q').  The
enhanced separation oracle (ESO) first tries a value cut, then the point-ray
LP (PRLP) with a persistent inner approximation V_p (Algorithm 2 of the paper).
No external MIP cut families (their C = -1 setting).
"""
from __future__ import annotations

import time

import gurobipy as gp
import numpy as np
from gurobipy import GRB

from .double_oracle import Result
from .game import MixedProfile
from .oracle import BestResponseOracle, env


class ESO:
    def __init__(self, game, p, oracle, tol):
        self.game, self.p, self.oracle, self.tol = game, p, oracle, tol
        self.V = []

    def _prlp(self, x):
        # persistent PRLP: one row per stored vertex, objective updated in place
        if not hasattr(self, "_m"):
            d = len(x)
            m = gp.Model(env=env())
            m.Params.Threads = 1
            self._pp = m.addVars(d, lb=0.0)
            self._pm = m.addVars(d, lb=0.0)
            self._pi0 = m.addVar(lb=-GRB.INFINITY)
            m.addConstr(gp.quicksum(self._pp.values()) + gp.quicksum(self._pm.values()) == 1)
            m.ModelSense = GRB.MAXIMIZE
            self._m, self._nrows = m, 0
        m, pp, pm, pi0 = self._m, self._pp, self._pm, self._pi0
        d = len(x)
        for v in self.V[self._nrows:]:
            nz = np.nonzero(v)[0]
            m.addLConstr(gp.LinExpr([(v[j], pp[j]) for j in nz] + [(-v[j], pm[j]) for j in nz] + [(-1.0, pi0)]), GRB.LESS_EQUAL, 0.0)
        self._nrows = len(self.V)
        for j in range(d):
            pp[j].Obj = x[j]
            pm[j].Obj = -x[j]
        pi0.Obj = -1.0
        m.optimize()
        pi = np.array([pp[j].X - pm[j].X for j in range(d)])
        return m.ObjVal, pi, pi0.X, None

    def _weights(self, x):
        """Convex multipliers expressing x in conv(V) (min L1 residual)."""
        V = np.array(self.V)
        m = gp.Model(env=env())
        m.Params.Threads = 1
        a = m.addMVar(len(V), lb=0.0)
        e = m.addMVar(len(x), lb=0.0)
        m.addConstr(a.sum() == 1)
        m.addConstr(V.T @ a - x <= e)
        m.addConstr(x - V.T @ a <= e)
        m.setObjective(e.sum(), GRB.MINIMIZE)
        m.optimize()
        w = np.maximum(a.X, 0)
        return w / w.sum()

    def separate(self, x, g):
        """Return ('yes', (V, alpha)) or ('no', (pi, pi0)) with pi.x <= pi0 a cut."""
        xb, z = self.oracle.solve(g)                      # value-cut test
        if not any(np.array_equal(xb, v) for v in self.V):
            self.V.append(xb)
        # x is optimal over the outer approximation, so g.x >= z; if strictly,
        # x is not in conv(X) and g.x <= z is a value cut (Prop. 1 of the paper)
        if z < float(g @ x) - self.tol:
            return "no", (g.copy(), z), "value"
        if np.max(np.abs(xb - x)) <= 1e-9:
            return "yes", ([xb], np.ones(1)), None
        if not any(np.array_equal(xb, v) for v in self.V):
            self.V.append(xb)
        while True:
            viol, pi, pi0, alpha = self._prlp(x)
            if viol <= self.tol:
                return "yes", (list(self.V), self._weights(x)), None
            nu, val = self.oracle.solve(pi)
            if val < float(pi @ x) - self.tol:
                return "no", (pi, val), "eso"
            if any(np.array_equal(nu, v) for v in self.V):
                raise RuntimeError("ESO cycling (numerics)")
            self.V.append(nu)


class PAG:
    """LCP of the polyhedrally approximated game, as a Gurobi model with SOS1."""

    def __init__(self, game, objective="F", threads=1):
        self.game, self.objective = game, objective
        self.G = [np.vstack([game.A[p], np.eye(game.dim(p))]) for p in range(game.n)]
        self.h = [np.concatenate([game.b[p], game.ub[p]]) for p in range(game.n)]

    def add_cut(self, p, pi, pi0):
        self.G[p] = np.vstack([self.G[p], pi[None, :]])
        self.h[p] = np.append(self.h[p], pi0)

    def solve(self, time_limit):
        g = self.game
        m = gp.Model(env=env())
        m.Params.Threads = 1
        m.Params.TimeLimit = max(1.0, time_limit)
        m.Params.FeasibilityTol = 1e-9
        m.Params.IntFeasTol = 1e-9
        X = [m.addMVar(g.dim(p), lb=0.0) for p in range(g.n)]
        for p in range(g.n):
            G, h = self.G[p], self.h[p]
            mu = m.addMVar(G.shape[0], lb=0.0)
            s = m.addMVar(g.dim(p), lb=0.0)       # G^T mu - grad
            t = m.addMVar(G.shape[0], lb=0.0)     # h - G x
            grad = g.c[p] + sum(g.Q[p][k].T @ X[k] for k in range(g.n) if k != p)
            m.addConstr(G.T @ mu - grad == s)
            m.addConstr(h - G @ X[p] == t)
            for j in range(g.dim(p)):
                m.addSOS(GRB.SOS_TYPE1, [X[p][j].item(), s[j].item()])
            for i in range(G.shape[0]):
                m.addSOS(GRB.SOS_TYPE1, [mu[i].item(), t[i].item()])
        if self.objective == "Q":
            sw = gp.QuadExpr()
            for p in range(g.n):
                sw += g.c[p] @ X[p]
                for k in range(g.n):
                    if k != p:
                        sw += X[k] @ g.Q[p][k] @ X[p]
            m.Params.NonConvex = 2
            m.setObjective(sw, GRB.MAXIMIZE)
        m.optimize()
        if m.SolCount == 0:
            return None
        return [np.array(X[p].X) for p in range(g.n)]


def solve_cnp(game, time_limit=300.0, tol=1e-6, objective="F", verbose=False):
    t0 = time.perf_counter()
    n = game.n
    oracles = [BestResponseOracle(game, p) for p in range(n)]
    esos = [ESO(game, p, oracles[p], tol) for p in range(n)]
    pag = PAG(game, objective)
    stats = dict(lcp_time=0.0, value_cuts=0, eso_cuts=0)
    it = 0
    while True:
        it += 1
        rem = time_limit - (time.perf_counter() - t0)
        if rem <= 0:
            return Result("time_limit", None, np.inf, time.perf_counter() - t0, it, stats)
        tl = time.perf_counter()
        xs = pag.solve(rem)
        stats["lcp_time"] += time.perf_counter() - tl
        if xs is None:
            return Result("time_limit", None, np.inf, time.perf_counter() - t0, it, stats)
        support, probs, cut = [], [], False
        for p in range(n):
            gp_ = game.gradient(p, xs)
            ans, data, kind = esos[p].separate(xs[p], gp_)
            if ans == "no":
                pag.add_cut(p, *data)
                stats["value_cuts" if kind == "value" else "eso_cuts"] += 1
                cut = True
            else:
                support.append(data[0]); probs.append(data[1])
        if verbose:
            print(f"CnP it {it}: cuts so far {stats}")
        if not cut:
            prof = MixedProfile(support, probs)
            stats["br_calls"] = sum(o.calls for o in oracles)
            return Result("NE", prof, 0.0, time.perf_counter() - t0, it, stats)
