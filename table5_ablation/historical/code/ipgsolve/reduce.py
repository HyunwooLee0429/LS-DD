"""Iterated elimination of dominated items (binary strategy sets).

Player p's payoff is linear in x_p with coefficients g_p(xbar_{-p}) = c_p + sum_k Q[p][k]^T xbar_k.
Keep a box [L_k, U_k] that contains the mean strategy of player k in EVERY mixed NE (initially
[0, 1]).  Over the box, each coefficient g_pj lies in an interval [lo_pj, hi_pj].

  * If hi_pj < 0 and A_p[:, j] >= 0 in every row, then any x with x_j = 1 can drop item j,
    stay feasible and strictly gain, so item j is in no best response.  Every support
    strategy of a mixed NE is a best response, so x_pj = 0 in all of them: set U_pj = 0.
  * If lo_pj > 0 and A_p[:, j] <= 0 in every row, adding item j keeps feasibility and strictly
    gains, so x_pj = 1 in every best response: set L_pj = 1.

Both steps only use that the box contains every mixed NE, and they return a smaller box with
the same property, so the test can be repeated to a fixed point.  The fixings hold in every
mixed NE, hence they preserve the welfare optimum over all mixed NE.  Checked against
enumeration in tests/test_reduce.py.
"""
from __future__ import annotations

import numpy as np


def coefficient_ranges(game, p, L, U):
    """Interval [lo, hi] of each payoff coefficient of player p when xbar_k ranges over the
    box [L_k, U_k] for every opponent k."""
    lo = np.array(game.c[p], float)
    hi = lo.copy()
    for k in range(game.n):
        if k == p:
            continue
        Qt = np.asarray(game.Q[p][k], float).T          # (m_p, m_k): g += Qt @ xbar_k
        lo = lo + np.minimum(Qt * L[k], Qt * U[k]).sum(axis=1)
        hi = hi + np.maximum(Qt * L[k], Qt * U[k]).sum(axis=1)
    return lo, hi


def iterated_dominance(game, max_rounds=100):
    """Returns (L, U, rounds): per-player bound vectors on the mean strategy, valid for every
    mixed NE.  Item j of player p is fixed to 0 when U[p][j] == 0 and to 1 when L[p][j] == 1."""
    n = game.n
    for p in range(n):
        if not (np.all(game.integer[p]) and np.all(game.lb[p] == 0) and np.all(game.ub[p] == 1)):
            raise NotImplementedError("binary strategy sets only")
    L = [np.zeros(game.dim(p)) for p in range(n)]
    U = [np.ones(game.dim(p)) for p in range(n)]
    A = [np.asarray(game.A[p], float).reshape(-1, game.dim(p)) for p in range(n)]
    can_drop = [np.all(A[p] >= 0, axis=0) for p in range(n)]     # removing j never breaks feasibility
    can_add = [np.all(A[p] <= 0, axis=0) for p in range(n)]      # adding j never breaks feasibility
    rounds = 0
    for rounds in range(1, max_rounds + 1):
        changed = False
        for p in range(n):
            lo, hi = coefficient_ranges(game, p, L, U)
            free = L[p] < U[p]
            zero = free & can_drop[p] & (hi < 0)
            one = free & can_add[p] & (lo > 0)
            if zero.any():
                U[p][zero] = 0.0; changed = True
            if one.any():
                L[p][one] = 1.0; changed = True
        if not changed:
            break
    return L, U, rounds


def fixed_items(L, U):
    """{player: {item: value}} for the fixed items."""
    out = []
    for Lp, Up in zip(L, U):
        out.append({int(j): int(Lp[j]) for j in np.where(Lp == Up)[0]})
    return out
