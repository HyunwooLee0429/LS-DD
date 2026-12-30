"""Welfare selection by row-and-column generation over sampled strategies.

Restricted master (exact for the sampled game):
    max  sum_p v_p
    s.t. v_p >= u_p(s; lambda_{-p})   for s in S_p        (equilibrium rows)
         (v_p - u_p(s; lambda_{-p})) * lambda_ps = 0     (SOS1)
         sum_s lambda_ps = 1,  lambda >= 0
At an equilibrium v_p is player p's payoff, so the objective is linear.

Rows: a master solution that is not an IPG equilibrium is cut off by adding
the violating best response x (the value-function / equilibrium inequality
v_p >= u_p(x; lambda_{-p}), linear in the master variables).
Columns: to reach better equilibria we price *welfare* directions -- for each
player the pure strategy maximising the gradient of total welfare at the
current means (a DP / knapsack call like a best response).  Every master
solution returned is certified by best responses, so the output is always an
exact mixed NE; optimality is w.r.t. the generated strategies only.
"""
from __future__ import annotations

import time

import numpy as np

from .double_oracle import Result, _key, solve_pdo
from .game import MixedProfile
from .lemke import polymatrix_payoffs, solve_polymatrix_mip
from .oracle import BestResponseOracle


def _embed(prof, S):
    """Probabilities of an incumbent profile on the (grown) sample S."""
    out = []
    for p in range(len(S)):
        w = np.zeros(len(S[p]))
        idx = {_key(x): j for j, x in enumerate(S[p])}
        for pr, x in zip(prof.probs[p], prof.support[p]):
            w[idx[_key(x)]] += pr
        out.append(w)
    return out


def welfare_gradient(game, p, xs):
    """d/dx_p of sum_k u_k: own payoff gradient + effect on the others."""
    g = game.gradient(p, xs)
    for k in range(game.n):
        if k != p:
            g = g + game.Q[k][p] @ xs[k]      # x_p^T Q[k][p] x_k term in u_k
    return g


def select_welfare(game, time_limit=60.0, tol=1e-6, rounds=30, mip_time=10.0, base=None, starts=8, seed=0, patience=3):
    rng = np.random.default_rng(seed)
    t0 = time.perf_counter()
    n = game.n
    oracles = [BestResponseOracle(game, p) for p in range(n)]
    base = base or solve_pdo(game, time_limit=time_limit / 2, oracles=oracles)
    S = [list(s) for s in base.profile.support]
    keys = [set(_key(x) for x in s) for s in S]
    # seed: all strategies PDO sampled are not kept (only support); add monopoly + welfare BRs
    best_prof = base.profile
    xs0 = base.profile.means()
    best_sw = sum(game.payoff(p, xs0) for p in range(n))
    history = [best_sw]
    stats = dict(master=0, rows=0, cols=0)

    def add(p, x):
        k = _key(x)
        if k not in keys[p]:
            keys[p].add(k); S[p].append(x); return True
        return False

    stale = 0
    for rd in range(rounds):
        if time.perf_counter() - t0 > time_limit:
            break
        # welfare-pricing columns: welfare gradient at the incumbent, plus
        # coordinate ascent on total welfare over pure profiles (random starts)
        xs = best_prof.means()
        newc = 0
        for p in range(n):
            xw, _ = oracles[p].solve(welfare_gradient(game, p, xs))
            newc += add(p, xw)
        for start in range(starts):
            if start == 0:
                cur = [np.array(x) for x in xs]
            else:
                cur = [S[p][rng.integers(len(S[p]))].copy() if rng.random() < 0.5
                       else oracles[p].solve(rng.normal(size=game.dim(p)))[0] for p in range(n)]
            for _ in range(20):
                changed = False
                for p in rng.permutation(n):
                    xw, _ = oracles[p].solve(welfare_gradient(game, p, cur))
                    if not np.array_equal(xw, cur[p]):
                        cur[p] = xw; changed = True
                    newc += add(p, xw)
                if not changed:
                    break
        stats["cols"] += newc
        # master / row-generation loop
        while time.perf_counter() - t0 < time_limit:
            a, P = polymatrix_payoffs(game, S)
            start = _embed(best_prof, S)
            try:
                probs = solve_polymatrix_mip(a, P, [len(s) for s in S], welfare=True, start=start,
                                             time_limit=min(mip_time, max(1.0, time_limit - (time.perf_counter() - t0))))
            except RuntimeError:
                probs = start
            stats["master"] += 1
            prof = MixedProfile([list(s) for s in S], probs)
            xs = prof.means()
            viol = 0
            for p in range(n):
                g = game.gradient(p, xs)
                xb, zb = oracles[p].solve(g)
                if zb > g @ xs[p] + tol:
                    viol += add(p, xb)
            stats["rows"] += viol
            if viol == 0:
                sw = sum(game.payoff(p, xs) for p in range(n))
                if sw > best_sw + 1e-9:
                    best_sw, best_prof = sw, prof
                    stale = 0
                else:
                    stale += 1
                history.append(sw)
                break
        if stale >= patience:
            break
    stats["history"] = history
    stats["sample_sizes"] = [len(s) for s in S]
    return Result("NE", best_prof, 0.0, time.perf_counter() - t0, rd + 1, stats)
