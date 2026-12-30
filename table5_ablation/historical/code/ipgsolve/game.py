"""Separable (reciprocally-bilinear) integer programming games.

Each player p solves

    max_{x_p}  c_p . x_p + sum_{k != p} x_k^T Q[p][k] x_p
    s.t.       A_p x_p <= b_p,  lb_p <= x_p <= ub_p,  x_{p,j} integer for j in I_p.

Payoffs are linear in a player's own strategy, so the expected payoff of a
mixed profile depends only on the players' mean strategies (Carvalho et al.,
Cut-and-Play, Thm 1).  All algorithms in this package exploit that fact.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field

import numpy as np


@dataclass
class Game:
    c: list            # c[p]: (m_p,)
    Q: list            # Q[p][k]: (m_k, m_p); Q[p][p] ignored
    A: list            # A[p]: (r_p, m_p)
    b: list            # b[p]: (r_p,)
    lb: list
    ub: list
    integer: list      # integer[p]: bool mask (m_p,)
    name: str = "game"
    meta: dict = field(default_factory=dict)

    @property
    def n(self) -> int:
        return len(self.c)

    def dim(self, p: int) -> int:
        return len(self.c[p])

    # ---------------------------------------------------------------- payoffs
    def gradient(self, p: int, xs) -> np.ndarray:
        """Coefficient vector of player p's (linear) payoff given the others'
        (mean) strategies xs[k]."""
        g = np.array(self.c[p], dtype=float)
        for k in range(self.n):
            if k != p:
                g = g + self.Q[p][k].T @ xs[k]
        return g

    def payoff(self, p: int, xs) -> float:
        return float(self.gradient(p, xs) @ xs[p])

    def is_feasible(self, p: int, x, tol: float = 1e-7) -> bool:
        x = np.asarray(x, float)
        if np.any(x < self.lb[p] - tol) or np.any(x > self.ub[p] + tol):
            return False
        if self.A[p].size and np.any(self.A[p] @ x > self.b[p] + tol):
            return False
        xi = x[self.integer[p]]
        return bool(np.all(np.abs(xi - np.round(xi)) <= tol))


# ------------------------------------------------------------------ loaders
def load_carvalho(path: str) -> Game:
    """Read an instance in the format of github.com/mxmmargarida/IPG
    (Carvalho, Lodi, Pedroso, EJOR 2022).  Those are the 70 knapsack games
    also used in the Cut-and-Play paper."""
    with open(path, "rb") as f:
        m = int(np.load(f))
        n_I = list(np.load(f))
        n_C = list(np.load(f))
        _n_constr = list(np.load(f))
        c = list(np.load(f, allow_pickle=True))
        Q = list(np.load(f, allow_pickle=True))
        A = list(np.load(f, allow_pickle=True))
        b = list(np.load(f))
    cs, Qs, As, bs, lbs, ubs, ints = [], [], [], [], [], [], []
    for p in range(m):
        d = int(n_I[p]) + int(n_C[p])
        cs.append(np.asarray(c[p], float))
        As.append(np.asarray(A[p], float).reshape(-1, d))
        bs.append(np.asarray(b[p], float).reshape(-1))
        lbs.append(np.zeros(d))
        # binaries for integer part; continuous part unbounded above in the
        # original format (knapsack instances have no continuous vars)
        ub = np.full(d, np.inf)
        ub[: int(n_I[p])] = 1.0
        ubs.append(ub)
        mask = np.zeros(d, bool)
        mask[: int(n_I[p])] = True
        ints.append(mask)
    Qs = [[np.asarray(Q[p][k], float) for k in range(m)] for p in range(m)]
    # In the original code the payoff of p is c_p x_p + sum_k x_k^T Q[p][k] x_p
    # minus 0.5 x_p^T Q[p][p] x_p.  Q[p][p] = 0 for the knapsack game.
    for p in range(m):
        if np.any(Qs[p][p] != 0):
            raise NotImplementedError("own-quadratic terms not supported")
    name = os.path.splitext(os.path.basename(path))[0]
    return Game(cs, Qs, As, bs, lbs, ubs, ints, name=name)


def knapsack_game(n: int, m: int, ins: int, numb_ins: int = 10, seed=None) -> Game:
    """Random knapsack game with the exact generator of Carvalho et al.
    (profits U[-50,50), interactions U[-100,100) on the diagonal, weights
    U[-100,100), capacity = ins/(numb_ins+1) * sum(weights))."""
    rng = np.random.default_rng(seed)
    c = [rng.integers(-50, 50, size=m).astype(float) for _ in range(n)]
    Q = [[np.diag(rng.integers(-100, 100, size=m)).astype(float) for _ in range(n)] for _ in range(n)]
    for p in range(n):
        Q[p][p] = np.zeros((m, m))
    A = [rng.integers(-100, 100, size=(1, m)).astype(float) for _ in range(n)]
    b = [np.array([float(int((ins / (numb_ins + 1)) * A[p].sum()))]) for p in range(n)]
    return Game(c, Q, A, b, [np.zeros(m)] * n, [np.ones(m)] * n,
                [np.ones(m, bool)] * n, name=f"KP_{n}_{m}_{ins}_s{seed}")


# ----------------------------------------------------------- mixed profiles
@dataclass
class MixedProfile:
    support: list      # support[p]: list of pure strategies (np arrays)
    probs: list        # probs[p]: np array of probabilities

    def mean(self, p: int) -> np.ndarray:
        return sum(w * s for w, s in zip(self.probs[p], self.support[p]))

    def means(self):
        return [self.mean(p) for p in range(len(self.support))]

    def support_sizes(self):
        return [int(np.sum(np.asarray(w) > 1e-12)) for w in self.probs]
