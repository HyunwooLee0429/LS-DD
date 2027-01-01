"""'DP-LCP': mixed equilibria from the knapsack dynamic program.

With the exact DD of each player's DP, conv(X_p) = {T_p y : y unit s-t flow}.
Player p's best response is a longest path; its LP dual variables are node
potentials pi_p = the DP value-to-go.  Hence (Carvalho et al. Thm 1)

   mixed NE  <=>  for every p:  y_p unit flow,  pi_p satisfies the Bellman
                 inequalities  pi_tail - pi_head >= r_a(y_{-p}),  and
                 y_a > 0  only on Bellman-tight arcs,

where r_a = gradient of p (depends linearly on the opponents' flows) on
1-arcs and 0 on 0-arcs.  This is a single LCP -- no cutting planes, no
sampling.  At an equilibrium player p's expected payoff equals pi_p(root),
so maximising social welfare over ALL mixed equilibria is a MILP with a
*linear* objective (sum of root potentials).  Solved here with big-M (bounds
are explicit from the data) and HiGHS, or Gurobi SOS1.
"""
from __future__ import annotations

import time

import numpy as np
import scipy.sparse as sp
from scipy.optimize import Bounds, LinearConstraint, milp

from .dd import build_dd
from .double_oracle import Result
from .game import MixedProfile


def _check_dd_game(game):
    """The DD payoffs use only own-linear and pairwise terms."""
    if any(game.has_own(p) for p in range(game.n)):
        raise NotImplementedError("DD models do not support own-quadratic payoffs")
    for p in range(game.n):
        if not (np.all(game.integer[p]) and np.all(game.lb[p] == 0)
                and np.all(game.ub[p] == 1)):
            raise NotImplementedError("binary strategy sets only")


def solve_dd(game, time_limit=300.0, objective="SW", dds=None, verbose=False, backend="gurobi"):
    t0 = time.perf_counter()
    n = game.n
    _check_dd_game(game)
    dds = dds or [build_dd(game.A[p], game.b[p]) for p in range(n)]
    t_build = time.perf_counter() - t0
    T = [sp.csr_matrix(dd.one_arc_matrix()) for dd in dds]
    # variable layout: for each p: y (arcs), pi (nodes), z (arcs)
    offs, cur = [], 0
    for dd in dds:
        offs.append((cur, cur + dd.n_arcs, cur + dd.n_arcs + dd.n_nodes))
        cur += 2 * dd.n_arcs + dd.n_nodes
    nv = cur
    rows, lo, hi = [], [], []

    def block(p):
        return offs[p]

    lb = np.zeros(nv); ub = np.ones(nv); integrality = np.zeros(nv)
    obj = np.zeros(nv)
    for p, dd in enumerate(dds):
        oy, opi, oz = block(p)
        A_, V_ = dd.n_arcs, dd.n_nodes
        # potential bounds
        colabs = np.abs(game.c[p]).copy()
        for k in range(n):
            if k != p:
                colabs += np.abs(game.Q[p][k]).sum(axis=0)
        G = float(colabs.sum()) + 1.0
        Mbig = 2 * G + float(colabs.max()) + 1.0
        lb[opi:opi + V_] = -G; ub[opi:opi + V_] = G
        lb[opi + dd.sink] = ub[opi + dd.sink] = 0.0
        integrality[oz:oz + A_] = 1
        obj[opi + dd.root] = -1.0 if objective == "SW" else 0.0   # milp minimises
        # flow conservation
        N = sp.csr_matrix(dd.incidence())
        e = np.zeros(V_); e[dd.root] = 1; e[dd.sink] = -1
        R = sp.lil_matrix((V_, nv)); R[:, oy:oy + A_] = N
        rows.append(R.tocsr()); lo.append(e); hi.append(e)
        # Bellman rows: pi_tail - pi_head - sum_k (Q_pk^T T_k)[layer,:] y_k  (>= c on 1-arcs, >= 0 on 0-arcs)
        Bp = sp.lil_matrix((A_, nv))
        ar = np.arange(A_)
        Bp[ar, opi + dd.tail] = 1.0
        Bp = Bp.tocsr() - sp.csr_matrix((np.ones(A_), (ar, opi + dd.head)), shape=(A_, nv))
        one = (dd.label == 1)
        S1 = sp.csr_matrix((np.ones(one.sum()), (np.where(one)[0], dd.layer[one])), shape=(A_, dd.m))
        rhs = np.zeros(A_); rhs[one] = game.c[p][dd.layer[one]]
        for k in range(n):
            if k != p:
                okk = block(k)[0]
                W = S1 @ sp.csr_matrix(game.Q[p][k].T) @ T[k]          # (A_p x arcs_k)
                W = sp.hstack([sp.csr_matrix((A_, okk)), W, sp.csr_matrix((A_, nv - okk - W.shape[1]))]).tocsr()
                Bp = Bp - W
        rows.append(Bp); lo.append(rhs); hi.append(np.full(A_, np.inf))
        # complementarity via big-M: slack <= M (1 - z)  and  y <= z
        Zc = sp.csr_matrix((np.full(A_, Mbig), (ar, oz + ar)), shape=(A_, nv))
        rows.append(Bp + Zc); lo.append(np.full(A_, -np.inf)); hi.append(rhs + Mbig)
        Y = sp.csr_matrix((np.concatenate([np.ones(A_), -np.ones(A_)]),
                           (np.concatenate([ar, ar]), np.concatenate([oy + ar, oz + ar]))), shape=(A_, nv))
        rows.append(Y); lo.append(np.full(A_, -np.inf)); hi.append(np.zeros(A_))
    Acon = sp.vstack(rows).tocsr()
    LO, HI = np.concatenate(lo), np.concatenate(hi)
    rem = max(1.0, time_limit - (time.perf_counter() - t0))
    if backend == "gurobi":
        res = _solve_gurobi(obj, Acon, LO, HI, integrality, lb, ub, rem, verbose)
    else:
        res = milp(obj, constraints=LinearConstraint(Acon, LO, HI),
                   integrality=integrality, bounds=Bounds(lb, ub),
                   options=dict(time_limit=rem, disp=verbose, mip_rel_gap=1e-9))
    stats = dict(build_time=t_build, arcs=[dd.n_arcs for dd in dds], nodes=[dd.n_nodes for dd in dds],
                 milp_status=res.status, bound=None if res.status not in (0, 1) else -getattr(res, "mip_dual_bound", np.nan))
    if res.x is None:
        return Result("time_limit", None, np.inf, time.perf_counter() - t0, 0, stats)
    support, probs = [], []
    for p, dd in enumerate(dds):
        oy = block(p)[0]
        y = np.clip(res.x[oy:oy + dd.n_arcs], 0, None)
        dec = dd.decompose(y)
        support.append([x for _, x in dec]); probs.append(np.array([f for f, _ in dec]))
    status = "NE" if res.status == 0 else "NE_nonoptimal"   # any feasible point is an NE
    stats["welfare_claimed"] = -res.fun if objective == "SW" else None
    return Result(status, MixedProfile(support, probs), 0.0, time.perf_counter() - t0, 1, stats)


# ------------------------------------------------------------- reductions for the DP-LCP
def reduced_dds(game, width=None):
    """DDs after iterated dominance (reduce.py): fixed items become forced arcs, items are
    ordered fixed-first then by decreasing |weight|.  Returns (dds, L, U) where [L_p, U_p]
    bounds player p's mean in every mixed NE."""
    from .reduce import iterated_dominance, fixed_items
    L, U, _ = iterated_dominance(game)
    fx = fixed_items(L, U)
    dds = []
    for p in range(game.n):
        A = np.asarray(game.A[p], float).reshape(-1, game.dim(p))
        order = np.array(sorted(range(game.dim(p)), key=lambda j: (j not in fx[p], -np.abs(A[:, j]).sum())))
        dds.append(build_dd(A, game.b[p], width=width, order=order, fixed=fx[p]))
    return dds, L, U


def _node_depth(dd):
    depth = np.full(dd.n_nodes, -1)
    depth[dd.root] = 0
    out = [[] for _ in range(dd.n_nodes)]
    for a in range(dd.n_arcs):
        out[dd.tail[a]].append(a)
    frontier = [dd.root]
    while frontier:
        nxt = []
        for v in frontier:
            for a in out[v]:
                h = dd.head[a]
                if depth[h] < 0:
                    depth[h] = depth[v] + 1; nxt.append(h)
        frontier = nxt
    return depth


def longest_to_sink(dd, arc_reward):
    """max over paths node -> sink of the summed arc rewards (every root-sink path has m arcs,
    so nodes are processed by decreasing depth)."""
    depth = _node_depth(dd)
    val = np.full(dd.n_nodes, -np.inf)
    val[dd.sink] = 0.0
    order = np.argsort(-depth[dd.tail])
    for a in order:
        t, h = dd.tail[a], dd.head[a]
        val[t] = max(val[t], arc_reward[a] + val[h])
    return val


def path_flow(dd, x):
    """0/1 arc vector of the root-sink path of the pure strategy x, or None if x is no path."""
    out = {}
    for a in range(dd.n_arcs):
        out[(int(dd.tail[a]), int(dd.label[a]))] = a
    y = np.zeros(dd.n_arcs)
    v = dd.root
    # follow the path; the item at each step is the layer of the arcs leaving v
    while v != dd.sink:
        a0, a1 = out.get((v, 0)), out.get((v, 1))
        item = dd.layer[a0 if a0 is not None else a1]
        a = a1 if x[item] > 0.5 else a0
        if a is None:
            return None
        y[a] = 1.0
        v = int(dd.head[a])
    return y


class _Res:
    pass


def _solve_gurobi(obj, A, LO, HI, integrality, lb, ub, tl, verbose):
    import gurobipy as gp
    from gurobipy import GRB
    from .oracle import env
    m = gp.Model(env=env())
    m.Params.OutputFlag = int(bool(verbose))
    m.Params.TimeLimit = tl
    m.Params.MIPGap = 1e-9
    m.Params.FeasibilityTol = 1e-9
    m.Params.IntFeasTol = 1e-9
    m.Params.Threads = 1
    vt = np.where(integrality > 0, GRB.BINARY, GRB.CONTINUOUS)
    x = m.addMVar(len(obj), lb=lb, ub=ub, vtype=vt)
    eq = np.isclose(LO, HI)
    fin_lo = np.isfinite(LO) & ~eq
    fin_hi = np.isfinite(HI) & ~eq
    if eq.any():
        m.addConstr(A[eq] @ x == LO[eq])
    if fin_lo.any():
        m.addConstr(A[fin_lo] @ x >= LO[fin_lo])
    if fin_hi.any():
        m.addConstr(A[fin_hi] @ x <= HI[fin_hi])
    m.setObjective(obj @ x, GRB.MINIMIZE)
    m.optimize()
    r = _Res()
    r.status = 0 if m.Status == GRB.OPTIMAL else (1 if m.SolCount else 2)
    r.x = np.array(x.X) if m.SolCount else None
    r.fun = m.ObjVal if m.SolCount else None
    r.mip_dual_bound = m.ObjBound if m.SolCount else None
    return r


def solve_dd_sd(game, time_limit=300.0, objective="SW", dds=None, verbose=False, arc_sos=False, threads=1,
                reduce=False, pi_bounds=False, start=None, presolve=-1):
    """DP-LCP without per-arc big-M: complementarity summed over arcs telescopes
    (flow conservation) to pi_p(root) - g_p(x_{-p}).x_p, so all arc
    complementarities are equivalent to ONE strong-duality constraint per player

        pi_p(root) <= c_p.x_p + sum_k x_k^T Q[p][k] x_p      (bilinear; '>=' holds by
                                                             weak duality via Bellman)

    Solved as a nonconvex MIQCP/MINLP by Gurobi (spatial branch-and-bound).
    Welfare = sum_p pi_p(root) stays linear.  arc_sos=True adds the per-arc
    SOS1 complementarity as redundant branching structure.

    reduce=True: DDs after iterated dominance (fixed items, fixed-first |w| ordering) and mean
    bounds from the dominance box.  pi_bounds=True: each node potential is bounded by the
    longest path to the sink under the lowest / highest possible arc rewards over the box
    (valid for the value-function potentials, which every equilibrium admits, so the optimum
    is unchanged).  start: a MixedProfile that is an NE (e.g. from PDO) used as MIP start.
    objective="SW" maximises welfare, "minSW" minimises it. Other values
    keep the legacy feasibility objective. presolve follows Gurobi's Presolve.
    Every returned profile should still be certified by the caller."""
    import gurobipy as gp
    from gurobipy import GRB
    from .oracle import env
    t0 = time.perf_counter()
    n = game.n
    _check_dd_game(game)
    Lb = [np.zeros(game.dim(p)) for p in range(n)]
    Ub = [np.ones(game.dim(p)) for p in range(n)]
    if reduce:
        rdds, Lb, Ub = reduced_dds(game)
        dds = dds or rdds
    dds = dds or [build_dd(game.A[p], game.b[p]) for p in range(n)]
    m = gp.Model(env=env())
    m.Params.OutputFlag = int(bool(verbose))
    m.Params.TimeLimit = time_limit
    m.Params.NonConvex = 2
    m.Params.Threads = threads
    m.Params.FeasibilityTol = 1e-9
    m.Params.MIPGap = 1e-9
    Y, PI, X = [], [], []
    for p, dd in enumerate(dds):
        colabs = np.abs(game.c[p]).copy()
        for k in range(n):
            if k != p:
                colabs += np.abs(game.Q[p][k]).sum(axis=0)
        G = float(colabs.sum()) + 1.0
        y = m.addMVar(dd.n_arcs, lb=0.0, ub=1.0)
        plo, phi = np.full(dd.n_nodes, -G), np.full(dd.n_nodes, G)
        if pi_bounds:
            from .reduce import coefficient_ranges
            lo, hi = coefficient_ranges(game, p, Lb, Ub)
            one = dd.label == 1
            rlo = np.where(one, lo[dd.layer], 0.0); rhi = np.where(one, hi[dd.layer], 0.0)
            plo, phi = longest_to_sink(dd, rlo), longest_to_sink(dd, rhi)
        pi = m.addMVar(dd.n_nodes, lb=plo, ub=phi)
        m.addConstr(pi[dd.sink] == 0)
        N = sp.csr_matrix(dd.incidence())
        e = np.zeros(dd.n_nodes); e[dd.root] = 1; e[dd.sink] = -1
        m.addConstr(N @ y == e)
        x = m.addMVar(dd.m, lb=Lb[p], ub=Ub[p])
        m.addConstr(x == sp.csr_matrix(dd.one_arc_matrix()) @ y)
        Y.append(y); PI.append(pi); X.append(x)
    for p, dd in enumerate(dds):
        # Bellman: pi_tail - pi_head >= r_a,  r_a = g_p[layer] on 1-arcs, 0 on 0-arcs
        one = dd.label == 1
        S1 = sp.csr_matrix((np.ones(one.sum()), (np.where(one)[0], dd.layer[one])), shape=(dd.n_arcs, dd.m))
        D = sp.csr_matrix((np.ones(dd.n_arcs), (np.arange(dd.n_arcs), dd.tail)), shape=(dd.n_arcs, dd.n_nodes)) \
            - sp.csr_matrix((np.ones(dd.n_arcs), (np.arange(dd.n_arcs), dd.head)), shape=(dd.n_arcs, dd.n_nodes))
        grad = game.c[p] + sum(game.Q[p][k].T @ X[k] for k in range(n) if k != p)   # linear in x_{-p}
        m.addConstr(D @ PI[p] - S1 @ grad >= 0)
        # strong duality (replaces every arc complementarity)
        payoff = game.c[p] @ X[p] + gp.quicksum(X[k] @ game.Q[p][k] @ X[p] for k in range(n) if k != p)
        m.addConstr(PI[p][dd.root] <= payoff)
        if arc_sos:
            sl = m.addMVar(dd.n_arcs, lb=0.0)
            m.addConstr(sl == D @ PI[p] - S1 @ grad)
            for a in range(dd.n_arcs):
                m.addSOS(GRB.SOS_TYPE1, [Y[p][a].item(), sl[a].item()])
    m.Params.Presolve = presolve
    if objective in ("SW", "minSW"):
        sense = GRB.MAXIMIZE if objective == "SW" else GRB.MINIMIZE
        m.setObjective(gp.quicksum(PI[p][dds[p].root] for p in range(n)), sense)
    started = False
    if start is not None:
        xs = start.means()
        flows = []
        for p, dd in enumerate(dds):
            yp = np.zeros(dd.n_arcs)
            for w, sup in zip(start.probs[p], start.support[p]):
                if w <= 0:
                    continue
                f = path_flow(dd, sup)
                if f is None:
                    flows = None; break
                yp += w * f
            if flows is None:
                break
            flows.append(yp)
        if flows is not None:
            for p, dd in enumerate(dds):
                g = game.gradient(p, xs)
                val = longest_to_sink(dd, np.where(dd.label == 1, g[dd.layer], 0.0))
                Y[p].Start = flows[p]; X[p].Start = xs[p]; PI[p].Start = val
            started = True
    m.optimize()
    try:
        bound = m.ObjBound
    except AttributeError:
        bound = None
    stats = dict(solver_status=m.Status, runtime=m.Runtime, arcs=[dd.n_arcs for dd in dds], nodes=[dd.n_nodes for dd in dds],
                 milp_status=0 if m.Status == GRB.OPTIMAL else (1 if m.SolCount else 2),
                 bound=bound,
                 welfare_claimed=m.ObjVal if m.SolCount else None, started=started,
                 gap=m.MIPGap if m.SolCount and m.IsMIP else None)
    if not m.SolCount:
        return Result("time_limit", None, np.inf, time.perf_counter() - t0, 1, stats)
    support, probs = [], []
    for p, dd in enumerate(dds):
        dec = dd.decompose(np.clip(Y[p].X, 0, None))
        support.append([x for _, x in dec]); probs.append(np.array([f for f, _ in dec]))
    return Result("NE" if stats["milp_status"] == 0 else "NE_nonoptimal", MixedProfile(support, probs),
                  0.0, time.perf_counter() - t0, 1, stats)
