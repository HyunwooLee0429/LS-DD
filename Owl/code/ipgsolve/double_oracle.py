"""Polymatrix double oracle (PDO) for mixed Nash equilibria of separable IPGs.

Inner approximation of each conv(X_p) by sampled pure strategies S_p (as in
SGM), but the sampled game is solved as a *polymatrix* game with one Lemke
run instead of support enumeration.  This is exact for any number of players
because payoffs are pairwise bilinear: player p's expected payoff depends on
the opponents only through their mean strategies.

Termination: if the sampled equilibrium is exact and is not an equilibrium of the IPG,
some player's best response beats every strategy in S_p, so it is new.
X_p finite => finite termination.  (With continuous variables, as in the lot-sizing games,
termination is to the tolerance only.)  Every iteration yields an epsilon-NE
certificate (max regret), so the method is anytime.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np

from .game import MixedProfile
from .lemke import PayoffCache, WarmPolymatrix, polymatrix_payoffs, solve_polymatrix, solve_polymatrix_mip
from .oracle import BestResponseOracle


@dataclass
class Result:
    status: str                 # 'NE', 'time_limit', 'stalled' (no new strategy although regret > tol)
    profile: MixedProfile | None
    regret: float
    time: float
    iters: int
    stats: dict = field(default_factory=dict)


def _key(x):
    return tuple(np.round(x, 9))


def brd_warmstart(game, oracles, S, keys, rounds, tol):
    """Gauss-Seidel best-response dynamics from the 'monopoly' profile.
    Every best response is added to S.  Returns a pure NE if found."""
    n = game.n
    xs = [np.zeros(game.dim(p)) for p in range(n)]
    for p in range(n):   # monopoly strategies (opponents play 0)
        xs[p], _ = oracles[p].solve(game.gradient(p, [np.zeros(game.dim(k)) for k in range(n)]))
    for p in range(n):
        if _key(xs[p]) not in keys[p]:
            keys[p].add(_key(xs[p])); S[p].append(xs[p])
    for _ in range(rounds):
        stable = True
        for p in range(n):
            g = game.gradient(p, xs)
            xb, zb = oracles[p].solve(g)
            if zb > game.pure_value(p, g, xs[p]) + tol:
                xs[p] = xb
                stable = False
                if _key(xb) not in keys[p]:
                    keys[p].add(_key(xb)); S[p].append(xb)
        if stable:
            return xs
    return None


def solve_pdo(game, time_limit=300.0, tol=1e-6, brd_rounds=None, add_all=True,
              oracles=None, verbose=False, pool=1, prune_after=2, select=None, warm=True,
              add_top=None, on_fail="inexact"):
    t0 = time.perf_counter()
    n = game.n
    oracles = oracles or [BestResponseOracle(game, p) for p in range(n)]
    S = [[] for _ in range(n)]
    keys = [set() for _ in range(n)]
    stats = dict(lemke_time=0.0, pivots=0, br_calls=0)
    if brd_rounds is None:
        brd_rounds = 3
    pure = brd_warmstart(game, oracles, S, keys, brd_rounds, tol)
    if pure is not None:
        prof = MixedProfile([[x] for x in pure], [np.ones(1) for _ in range(n)])
        stats["br_calls"] = sum(o.calls for o in oracles)
        stats["br_time"] = sum(o.time for o in oracles)
        stats["sample_sizes"] = [len(s) for s in S]
        return Result("NE", prof, 0.0, time.perf_counter() - t0, 0, stats)

    it = 0
    best = (np.inf, None)
    cache = PayoffCache(game)
    # active-set management: the restricted game is solved on a subset of the
    # sampled strategies; sampled strategies that become profitable are
    # re-activated before any best-response call (cheap pricing), and
    # strategies out of the support for `prune_after` rounds are deactivated.
    active = [list(range(len(S[p]))) for p in range(n)]
    age = [dict() for _ in range(n)]
    stats["inner"] = 0
    wsolver = WarmPolymatrix()
    last_sup, last_n = None, None      # support / sample sizes at the last exact restricted solve
    while True:
        it += 1
        tl = time.perf_counter()
        a, P = cache.update(S)
        for inner in range(10_000):
            sizes = [len(act) for act in active]
            aa = [a[p][active[p]] for p in range(n)]
            PP = [[P[p][k][np.ix_(active[p], active[k])] if k != p else None for k in range(n)] for p in range(n)]
            try:
                if warm:
                    pa, piv, meth = wsolver.solve(aa, PP, sizes, active)
                else:
                    pa, piv, meth = solve_polymatrix(aa, PP, sizes)
            except RuntimeError:
                if on_fail == "shrink" and last_sup is not None:
                    # shrink to the last exact support plus everything sampled since,
                    # and retry exactly; pricing re-activates what is still needed
                    small = [sorted(set(j for j in active[p] if j in last_sup[p] or j >= last_n[p]))
                             for p in range(n)]
                    if sum(map(len, small)) < sum(sizes):
                        active = small
                        wsolver.zb = {}
                        stats["shrink"] = stats.get("shrink", 0) + 1
                        continue
                # inexact step: an approximate restricted equilibrium still yields
                # useful best responses; termination is certified on the full
                # game, so correctness is unaffected
                from .lemke import fo_equilibrium
                _, avg, _, _, off_ = fo_equilibrium(aa, PP, sizes, iters=3000)
                pa = [avg[off_[p]:off_[p + 1]] for p in range(n)]
                piv, meth = 0, "inexact_fo"
                wsolver.zb = {}
            stats[meth] = stats.get(meth, 0) + 1
            stats["pivots"] += piv
            probs = []
            for p in range(n):
                w = np.zeros(len(S[p])); w[active[p]] = pa[p]; probs.append(w)
            if meth != "inexact_fo":
                last_sup = [set(np.where(w > 1e-12)[0]) for w in probs]
                last_n = [len(S[p]) for p in range(n)]
            if prune_after is None:
                break
            viol = False
            for p in range(n):
                u = a[p] + sum(P[p][k] @ probs[k] for k in range(n) if k != p)
                v = probs[p] @ u
                act = set(active[p])
                bad = [j for j in np.argsort(-u) if u[j] > v + tol and j not in act]
                if add_top is not None:     # column generation: most violated first
                    bad = bad[:add_top]
                if bad:
                    viol = True
                    active[p] = sorted(act | set(bad))
            if not viol:
                break
            stats["inner"] += 1
        stats["lemke_time"] += time.perf_counter() - tl
        prof = MixedProfile([list(s) for s in S], probs)
        xs = prof.means()
        regs = np.zeros(n)
        new = []
        for p in range(n):
            g = game.gradient(p, xs)
            cur = sum(w * game.pure_value(p, g, s) for w, s in zip(probs[p], S[p]) if w > 0)
            if pool > 1:
                sols = oracles[p].solve(g, pool=pool)
                xb, zb = sols[0]
                regs[p] = zb - cur
                if regs[p] > tol:
                    new += [(p, x) for x, z in sols if z > cur + tol]
                continue
            xb, zb = oracles[p].solve(g)
            regs[p] = zb - cur
            if regs[p] > tol:
                new.append((p, xb))
        r = float(regs.max())
        if r < best[0]:
            best = (r, prof)
        if verbose:
            print(f"it {it:3d} N={sum(len(s) for s in S)} act={sum(len(x) for x in active)} regret={r:.3e} pivots={piv} {meth} lemke_t={stats['lemke_time']:.1f}")
        if r <= tol and select == "sw" and not stats.get("sw_phase"):
            # selection phase: from now on solve the (full) sampled game for
            # its welfare-maximising equilibrium, keep adding best responses
            stats["sw_phase"] = it
            prune_after = None
            active = [list(range(len(S[p]))) for p in range(n)]
        if select == "sw" and stats.get("sw_phase"):
            a, P = cache.update(S)
            probs = solve_polymatrix_mip(a, P, [len(s) for s in S], welfare=True,
                                         time_limit=max(1.0, time_limit - (time.perf_counter() - t0)))
            prof = MixedProfile([list(s) for s in S], probs)
            xs = prof.means()
            regs = np.zeros(n); new = []
            for p in range(n):
                g = game.gradient(p, xs)
                xb, zb = oracles[p].solve(g)
                regs[p] = zb - sum(w * game.pure_value(p, g, s) for w, s in zip(probs[p], S[p]) if w > 0)
                if regs[p] > tol:
                    new.append((p, xb))
            r = float(regs.max())
            stats["sw_iters"] = stats.get("sw_iters", 0) + 1
            if r <= tol:
                status = "NE"
                break
        elif r <= tol:
            status = "NE"
            break
        if time.perf_counter() - t0 > time_limit:
            status = "time_limit"
            prof = best[1]
            r = best[0]
            break
        if not add_all:   # SGM-style: only the most violated player
            new = [max(new, key=lambda t: regs[t[0]])]
        added = 0
        for p, xb in new:
            k = _key(xb)
            if k not in keys[p]:
                keys[p].add(k); S[p].append(xb); active[p].append(len(S[p]) - 1); added += 1
        if added == 0:
            # every best response is already generated although the regret exceeds tol: the restricted
            # solve was inexact (first-order step) or only accurate to its own tolerance.  Nothing new
            # can be added, so stop and return the best profile as an epsilon-equilibrium.
            status = "stalled"
            prof = best[1]
            r = best[0]
            break
        if prune_after is not None:
            for p in range(n):
                keep = []
                for j in active[p]:
                    if j < len(probs[p]) and probs[p][j] <= 1e-12:
                        age[p][j] = age[p].get(j, 0) + 1
                    else:
                        age[p][j] = 0
                    if age[p][j] <= prune_after:
                        keep.append(j)
                active[p] = keep
    stats["br_calls"] = sum(o.calls for o in oracles)
    stats["br_time"] = sum(o.time for o in oracles)
    stats["sample_sizes"] = [len(s) for s in S]
    if warm and "wsolver" in locals():
        stats.update(wsolver.stats)
    return Result(status, prof, r, time.perf_counter() - t0, it, stats)
