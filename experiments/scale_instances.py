"""The generated scaling instances (Table 2), shared by scale.py (PDO) and zero_bench.py (ZERO),
so both solvers see identical games.  Same generator as Carvalho et al., more players / items /
constraints; the seed is 1000 n + 10 m + ins."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "code"))
import numpy as np
from ipgsolve.game import Game, knapsack_game


def multi_knapsack(n, m, r, ins, seed):
    g = knapsack_game(n, m, ins, 10, seed)
    rng = np.random.default_rng(seed + 10_000)
    A = [rng.integers(-100, 100, size=(r, m)).astype(float) for _ in range(n)]
    b = [np.floor((ins / 11) * A[p].sum(axis=1)) for p in range(n)]
    return Game(g.c, g.Q, A, b, g.lb, g.ub, g.integer, name=f"MKP_{n}_{m}_{r}_{ins}_s{seed}")


def configs(part):
    out = []
    if part in ("all", "1"):
        for n, m in [(2, 200), (2, 400), (3, 100), (3, 200), (5, 50), (5, 100), (10, 50)]:
            out += [("kp", n, m, 1, ins) for ins in range(1, 11)]
    if part in ("all", "2"):
        for n, m, r in [(3, 50, 5), (5, 50, 5), (3, 100, 10)]:
            out += [("mkp", n, m, r, ins) for ins in range(1, 11)]
        for n, m in [(20, 50), (10, 100)]:
            out += [("kp", n, m, 1, ins) for ins in range(1, 11)]
    if part.startswith("kp:"):          # one class of the m-SGM size ladder, e.g. "kp:2:140"
        _, n, m = part.split(":")
        out = [("kp", int(n), int(m), 1, ins) for ins in range(1, 11)]
    if part == "3":
        out = [("kp", 10, 100, 1, ins) for ins in range(1, 11)]
    return out


def make(fam, n, m, r, ins):
    seed = 1000 * n + 10 * m + ins
    return knapsack_game(n, m, ins, 10, seed) if fam == "kp" else multi_knapsack(n, m, r, ins, seed)
