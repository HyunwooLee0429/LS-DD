"""Lazy DP for welfare selection: DP-LCP over *relaxed* decision diagrams,
refined only where the equilibrium flow uses infeasible paths.

A width-W relaxed DD merges DP states, so its flow polytope R_p contains
conv(X_p).  The equilibrium conditions of the relaxed game are the DP-LCP
(Bellman inequalities + arc complementarity) on the relaxed DD, and at an
equilibrium each player's payoff is pi_p(root), so maximising welfare is a
MILP with a *linear* objective (CnP-MIP needs a nonconvex quadratic).  If the
flow of every player decomposes into feasible paths, the relaxed equilibrium
is an equilibrium of the IPG (optimal over R_p >= conv X_p, and supported in
X_p).  Otherwise the offending player's DD is refined (width doubled) --
refinement by node splitting instead of cutting planes.
"""
from __future__ import annotations

import time

import numpy as np

from .dd import build_dd
from .dd_game import solve_dd, solve_dd_sd
from .double_oracle import Result


def solve_relaxed_dd(game, width=8, time_limit=300.0, max_width=4096, verbose=False, backend="gurobi", formulation="sd", threads=1):
    t0 = time.perf_counter()
    n = game.n
    W = [width] * n
    hist = []
    while True:
        rem = time_limit - (time.perf_counter() - t0)
        if rem <= 1:
            return Result("time_limit", None, np.inf, time.perf_counter() - t0, len(hist), dict(history=hist))
        dds = [build_dd(game.A[p], game.b[p], width=W[p] if W[p] < max_width else None) for p in range(n)]
        if formulation == "sd":
            r = solve_dd_sd(game, time_limit=rem, objective="SW", dds=dds, threads=threads)
        else:
            r = solve_dd(game, time_limit=rem, objective="SW", dds=dds, backend=backend)
        arcs = [dd.n_arcs for dd in dds]
        if r.profile is None:
            hist.append(dict(W=list(W), arcs=arcs, status="no solution"))
            return Result("time_limit", None, np.inf, time.perf_counter() - t0, len(hist), dict(history=hist))
        bad = [p for p in range(n) if not all(game.is_feasible(p, x) for x in r.profile.support[p])]
        xs = r.profile.means()
        sw = sum(game.payoff(p, xs) for p in range(n))
        hist.append(dict(W=list(W), arcs=arcs, bad=bad, sw=sw, claimed=r.stats.get("welfare_claimed"), milp=r.stats.get("milp_status"),
                         bound=r.stats.get("bound")))
        if verbose:
            print(hist[-1], flush=True)
        if not bad:
            st = "NE" if r.stats.get("milp_status") == 0 else "NE_nonoptimal"
            return Result(st, r.profile, 0.0, time.perf_counter() - t0, len(hist), dict(history=hist))
        for p in bad:
            W[p] *= 2
