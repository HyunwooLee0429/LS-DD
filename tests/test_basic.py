"""Run from the family directory: python3 tests/test_basic.py"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "code"))
import glob
import numpy as np
from ipgsolve import load_carvalho, solve_pdo, knapsack_game
from ipgsolve.lemke import solve_polymatrix
from ipgsolve.verify import certify


def test_polymatrix_random():
    rng = np.random.default_rng(0)
    for _ in range(100):
        n = rng.integers(2, 5); sizes = list(rng.integers(1, 8, size=n))
        a = [rng.integers(-50, 50, size=s).astype(float) for s in sizes]
        P = [[rng.integers(-99, 99, size=(sizes[p], sizes[k])).astype(float) if k != p else None
              for k in range(n)] for p in range(n)]
        pr, _, _ = solve_polymatrix(a, P, sizes)
        for p in range(n):
            u = a[p] + sum(P[p][k] @ pr[k] for k in range(n) if k != p)
            assert u.max() - pr[p] @ u < 1e-6


def test_published_small():
    for f in sorted(glob.glob("instances/knapsack_carvalho/Game_*_10_*.npy")):
        g = load_carvalho(f)
        r = solve_pdo(g)
        assert r.status == "NE" and certify(g, r.profile)["ok"], f


def test_many_players():
    g = knapsack_game(6, 30, 5, 10, seed=7)
    r = solve_pdo(g)
    assert r.status == "NE" and certify(g, r.profile)["ok"]


if __name__ == "__main__":
    test_polymatrix_random(); test_published_small(); test_many_players()
    print("all tests passed")
