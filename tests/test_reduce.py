"""Item fixing (reduce.iterated_dominance) against enumeration.

The claim: every fixed item takes its fixed value in EVERY best response to EVERY opponent
profile whose means lie in the final box, and the box contains every mixed NE.  We check:

 1. best responses by full enumeration of X_p, at many opponent means sampled from the final
    box (vertices, random interior points), respect every fixing whenever the best response
    is unique -- and when it is not, every optimal x respects it;
 2. end to end: on small games the welfare-optimal NE from the exact DD model is the same
    with and without the reduction, and the reduced model's equilibrium is certified.

Games are generated with mixed-sign weights, several rows and non-diagonal Q so that the
general (interval-arithmetic) case is exercised, not only the diagonal knapsack games.
"""
import itertools
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "code"))
import numpy as np

from ipgsolve.game import Game, knapsack_game
from ipgsolve.reduce import iterated_dominance, fixed_items


def random_game(n, m, r, seed, diag=True):
    rng = np.random.default_rng(seed)
    c = [rng.integers(-50, 50, size=m).astype(float) for _ in range(n)]
    if diag:
        Q = [[np.diag(rng.integers(-100, 100, size=m)).astype(float) for _ in range(n)] for _ in range(n)]
    else:
        Q = [[rng.integers(-30, 30, size=(m, m)).astype(float) for _ in range(n)] for _ in range(n)]
    for p in range(n):
        Q[p][p] = np.zeros((m, m))
    A = [rng.integers(-40, 100, size=(r, m)).astype(float) for _ in range(n)]
    b = [np.floor(0.5 * np.abs(A[p]).sum(axis=1)) for p in range(n)]
    return Game(c, Q, A, b, [np.zeros(m)] * n, [np.ones(m)] * n, [np.ones(m, bool)] * n,
                name=f"R_{n}_{m}_{r}_{seed}")


def feasible_points(game, p):
    pts = [np.array(bits) for bits in itertools.product((0.0, 1.0), repeat=game.dim(p))]
    return np.array([x for x in pts if game.is_feasible(p, x)])


def check_best_responses(game, samples=60, seed=0):
    L, U, _ = iterated_dominance(game)
    fx = fixed_items(L, U)
    rng = np.random.default_rng(seed)
    X = [feasible_points(game, p) for p in range(game.n)]
    nfixed = sum(len(f) for f in fx)
    for s in range(samples):
        if s < 8:          # box vertices (random corners)
            xs = [np.where(rng.random(game.dim(k)) < 0.5, L[k], U[k]) for k in range(game.n)]
        else:
            xs = [L[k] + rng.random(game.dim(k)) * (U[k] - L[k]) for k in range(game.n)]
        for p in range(game.n):
            if not fx[p]:
                continue
            vals = X[p] @ game.gradient(p, xs)
            opt = X[p][vals >= vals.max() - 1e-9]
            for j, v in fx[p].items():
                assert np.all(opt[:, j] == v), (game.name, p, j, v)
    return nfixed


def test_best_responses():
    total = 0
    for seed in range(40):
        for (n, m, r, diag) in [(2, 8, 1, True), (3, 7, 1, True), (2, 7, 2, False), (3, 6, 2, False)]:
            total += check_best_responses(random_game(n, m, r, seed, diag), seed=seed)
    for seed in range(20):     # the benchmark generator itself
        total += check_best_responses(knapsack_game(3, 8, 1 + seed % 10, 10, seed), seed=seed)
    assert total > 50, "the test must actually exercise fixings"
    print("best-response check passed,", total, "fixings exercised")


def dd_paths(dd):
    out_arcs = {}
    for a in range(dd.n_arcs):
        out_arcs.setdefault(int(dd.tail[a]), []).append(a)
    res, stack = set(), [(dd.root, ())]
    while stack:
        v, arcs = stack.pop()
        if v == dd.sink:
            x = np.zeros(dd.m)
            for a in arcs:
                if dd.label[a] == 1:
                    x[dd.layer[a]] = 1
            res.add(tuple(x)); continue
        for a in out_arcs.get(v, []):
            stack.append((int(dd.head[a]), arcs + (a,)))
    return res


def test_dd_order_and_fixing():
    """Paths of the DD = feasible points (with any item order), and = feasible points that
    respect the fixings when items are fixed."""
    from ipgsolve.dd import build_dd
    checked = 0
    for seed in range(30):
        g = random_game(3, 7, 1 + seed % 2, seed)
        L, U, _ = iterated_dominance(g)
        fx = fixed_items(L, U)
        rng = np.random.default_rng(seed)
        for p in range(g.n):
            X = {tuple(x) for x in feasible_points(g, p)}
            for order in (None, rng.permutation(g.dim(p)), np.argsort(-np.abs(g.A[p]).sum(axis=0))):
                assert dd_paths(build_dd(g.A[p], g.b[p], order=order)) == X
                want = {x for x in X if all(x[j] == v for j, v in fx[p].items())}
                assert dd_paths(build_dd(g.A[p], g.b[p], order=order, fixed=fx[p])) == want
                checked += 1
    print("DD order/fixing check passed on", checked, "cases")


def test_reduced_welfare_optimum():
    """End to end: the welfare-optimal NE of the exact DD model is unchanged by the reductions
    (item fixing, ordering, pi bounds, PDO warm start), and the reduced model's NE certifies."""
    import glob
    from ipgsolve import load_carvalho, solve_pdo
    from ipgsolve.dd_game import solve_dd_sd
    from ipgsolve.verify import certify
    here = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "instances", "knapsack_carvalho")
    files = sorted(glob.glob(os.path.join(here, "Game_2_5_*.npy")))[:5] + sorted(glob.glob(os.path.join(here, "Game_3_5_*.npy")))[:5]
    for f in files:
        g = load_carvalho(f)
        a = solve_dd_sd(g, time_limit=60)
        b = solve_dd_sd(g, time_limit=60, reduce=True, pi_bounds=True, start=solve_pdo(g).profile)
        assert a.stats["milp_status"] == 0 and b.stats["milp_status"] == 0
        assert abs(a.stats["welfare_claimed"] - b.stats["welfare_claimed"]) <= 1e-6 * max(1, abs(a.stats["welfare_claimed"]))
        assert certify(g, b.profile)["ok"]
    print("reduced welfare optimum check passed on", len(files), "instances")


if __name__ == "__main__":
    test_best_responses()
    test_dd_order_and_fixing()
    test_reduced_welfare_optimum()
