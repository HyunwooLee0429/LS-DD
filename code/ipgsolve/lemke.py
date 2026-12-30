"""Lemke's complementary pivoting algorithm (lexicographic, dense tableau)
and the polymatrix-game LCP used for restricted (sampled) games.

Polymatrix LCP (Miller & Zucker 1991).  Player p has pure strategies s in
S_p and cost matrices B_pk (all entries > 0, including k = p).  Find
lambda >= 0, v >= 0 with

    w_lambda = B lambda - E v >= 0,   lambda . w_lambda = 0
    w_v      = E^T lambda - 1 >= 0,    v . w_v = 0.

M = [[B, -E], [E^T, 0]] is copositive-plus when B > 0 entrywise, and the LCP
is feasible, so Lemke's algorithm with a positive covering vector never ends
on a secondary ray (Cottle, Pang & Stone, Thm 4.4.13).
"""
from __future__ import annotations

import numpy as np


class RayTermination(RuntimeError):
    pass


def lemke(M, q, d=None, max_pivots=None, tol=1e-11):
    """Solve w = q + M z, w, z >= 0, w.z = 0.  Returns (z, pivots)."""
    M = np.asarray(M, float)
    q = np.asarray(q, float)
    N = len(q)
    if max_pivots is None:
        max_pivots = 200 * N + 5000    # cycling guard; fallbacks handle failures
    if np.all(q >= 0):
        return np.zeros(N), 0
    d = np.ones(N) if d is None else np.asarray(d, float)
    # Tableau rows: [ I (w) | -M (z) | -d (z0) | q ]   (equations I w - M z - d z0 = q)
    T = np.hstack([np.eye(N), -M, -d[:, None], q[:, None]])
    basis = list(range(N))            # variable index in each row; w_i = i, z_i = N+i, z0 = 2N
    Z0 = 2 * N
    RHS = 2 * N + 1

    def pivot(r, col):
        T[r] /= T[r, col]
        colv = T[:, col].copy()
        colv[r] = 0.0
        T[:] -= np.outer(colv, T[r])
        basis[r] = col

    def lex_min_ratio(col):
        a = T[:, col]
        rows = np.where(a > tol)[0]
        if rows.size == 0:
            return None
        # lexicographic: (rhs, B^{-1}) / a ; B^{-1} are the w columns
        cand = rows
        keys = [T[:, RHS]] + [T[:, j] for j in range(N)]
        for key in keys:
            ratios = key[cand] / a[cand]
            mn = ratios.min()
            cand = cand[ratios <= mn + 1e-12 * max(1.0, abs(mn))]
            if cand.size == 1:
                break
        return int(cand[0])

    # initial pivot: z0 enters, most negative q_i/d_i leaves
    r = int(np.argmin(q / d))
    leaving = basis[r]
    pivot(r, Z0)
    pivots = 1
    while pivots < max_pivots:
        entering = leaving + N if leaving < N else leaving - N
        r = lex_min_ratio(entering)
        if r is None:
            raise RayTermination("secondary ray")
        leaving = basis[r]
        pivot(r, entering)
        pivots += 1
        if leaving == Z0:
            z = np.zeros(N)
            for i, var in enumerate(basis):
                if N <= var < 2 * N:
                    z[var - N] = T[i, RHS]
            return np.maximum(z, 0.0), pivots
    raise RuntimeError("Lemke: pivot limit")


def lemke_exact(M, q, d=None, max_pivots=None):
    """Lemke with integer (Bareiss) pivoting and exact lexicographic ratio
    test.  M, q, d must be integral.  Returns (z as Fractions, pivots).
    No tolerances: cannot cycle, cannot mis-pivot."""
    from fractions import Fraction
    M = np.asarray(M)
    N = len(q)
    if max_pivots is None:
        max_pivots = 100 * N + 1000
    if all(int(v) >= 0 for v in q):
        return [Fraction(0)] * N, 0
    d = [1] * N if d is None else [int(v) for v in d]
    T = np.empty((N, 2 * N + 2), dtype=object)
    for i in range(N):
        for j in range(N):
            T[i, j] = 1 if i == j else 0
            T[i, N + j] = -int(M[i, j])
        T[i, 2 * N] = -d[i]
        T[i, 2 * N + 1] = int(q[i])
    Z0, RHS = 2 * N, 2 * N + 1
    basis = list(range(N))
    det = 1

    def pivot(r, c):
        nonlocal det
        piv = T[r, c]
        rowr = T[r, :].copy()
        colc = T[:, c].copy()
        T[:, :] = (T * piv - np.outer(colc, rowr)) // det   # exact division
        T[r, :] = rowr
        det = piv
        basis[r] = c

    def ratio_row(c):
        sgn = 1 if det > 0 else -1
        cand = [i for i in range(N) if T[i, c] * sgn > 0]
        if not cand:
            return None
        for key in [RHS] + list(range(N)):
            vals = [Fraction(T[i, key], T[i, c]) for i in cand]
            mn = min(vals)
            cand = [i for i, v in zip(cand, vals) if v == mn]
            if len(cand) == 1:
                break
        return cand[0]

    # initial pivot: z0 enters at the row minimising q_i / d_i
    r = min(range(N), key=lambda i: Fraction(int(q[i]), d[i]))
    leaving = basis[r]
    pivot(r, Z0)
    pivots = 1
    while pivots < max_pivots:
        entering = leaving + N if leaving < N else leaving - N
        r = ratio_row(entering)
        if r is None:
            raise RayTermination("secondary ray")
        leaving = basis[r]
        pivot(r, entering)
        pivots += 1
        if leaving == Z0:
            z = [Fraction(0)] * N
            for i, var in enumerate(basis):
                if N <= var < 2 * N:
                    z[var - N] = Fraction(T[i, RHS], det)
            return z, pivots
    raise RuntimeError("Lemke (exact): pivot limit")


class PayoffCache:
    """Incrementally maintained restricted-game payoff blocks."""

    def __init__(self, game):
        self.game = game
        n = game.n
        self.X = [np.zeros((0, game.dim(p))) for p in range(n)]
        self.a = [np.zeros(0) for _ in range(n)]
        self.P = [[np.zeros((0, 0)) if k != p else None for k in range(n)] for p in range(n)]
        # QX[p][k] = X_k Q[p][k]  (rows: strategies of k) for fast new rows
        self.QX = [[np.zeros((0, game.dim(p))) if k != p else None for k in range(n)] for p in range(n)]

    def update(self, S):
        g, n = self.game, self.game.n
        new = [np.array(S[p][len(self.X[p]):]).reshape(-1, g.dim(p)) for p in range(n)]
        for p in range(n):
            if len(new[p]):
                self.a[p] = np.concatenate([self.a[p], new[p] @ g.c[p] + np.array([g.own(p, s) for s in new[p]])])
        for p in range(n):
            for k in range(n):
                if k == p:
                    continue
                if len(new[k]):
                    self.QX[p][k] = np.vstack([self.QX[p][k], new[k] @ g.Q[p][k]])
                old = self.P[p][k]
                Xp_all = np.vstack([self.X[p], new[p]])
                # new columns (new k strategies) for old p rows, then new p rows for all k
                cols = self.X[p] @ self.QX[p][k][len(self.X[k]):].T
                top = np.hstack([old, cols])
                rows = new[p] @ self.QX[p][k].T
                self.P[p][k] = np.vstack([top, rows])
        for p in range(n):
            self.X[p] = np.vstack([self.X[p], new[p]])
        return self.a, self.P


def polymatrix_payoffs(game, S):
    """Payoff blocks of the restricted game.  P[p][k][s,t] = payoff to p
    playing S[p][s] against S[k][t] (k != p); a[p][s] = own linear term."""
    n = game.n
    X = [np.array(S[p]) for p in range(n)]          # (|S_p|, m_p)
    a = [X[p] @ game.c[p] + np.array([game.own(p, s) for s in X[p]]) for p in range(n)]
    P = [[None] * n for _ in range(n)]
    for p in range(n):
        for k in range(n):
            if k != p:
                P[p][k] = X[p] @ game.Q[p][k].T @ X[k].T   # s,t -> x_t^T Q x_s
    return a, P


def _utils(a, P, probs, p):
    return a[p] + sum(P[p][k] @ probs[k] for k in range(len(a)) if k != p)


def polish_linsolve(a, P, sizes, support):
    """Support equalisation by a dense linear solve (square when the
    equilibrium is nondegenerate).  Returns probs or None."""
    n = len(sizes)
    sup = [sorted(support[p]) for p in range(n)]
    idx, o = [], 0
    for p in range(n):
        idx.append(list(range(o, o + len(sup[p])))); o += len(sup[p])
    nl = o
    K = np.zeros((nl + n, nl + n)); r = np.zeros(nl + n)
    row = 0
    for p in range(n):
        for s in sup[p]:          # a_p[s] + sum_k P_pk[s, supp_k] lam_k - v_p = 0
            for k in range(n):
                if k != p:
                    K[row, idx[k]] = P[p][k][s, sup[k]]
            K[row, nl + p] = -1.0
            r[row] = -a[p][s]
            row += 1
    for p in range(n):
        K[row, idx[p]] = 1.0; r[row] = 1.0; row += 1
    try:
        sol = np.linalg.solve(K, r)
    except np.linalg.LinAlgError:
        return None
    probs = []
    for p in range(n):
        w = np.zeros(sizes[p]); w[sup[p]] = sol[idx[p]]
        if np.any(w < -1e-12):
            return None
        w = np.maximum(w, 0); probs.append(w / w.sum())
    return probs


def polish(a, P, sizes, support, tol=1e-9):
    """Given candidate supports, recover an exact equilibrium by an LP
    (polymatrix => equilibrium conditions are linear once supports are fixed).
    Returns probs or None."""
    import gurobipy as gp
    from gurobipy import GRB
    from .oracle import env
    n = len(sizes)
    m = gp.Model(env=env())
    m.Params.Threads = 1
    m.Params.FeasibilityTol = 1e-9
    lam = [m.addMVar(sizes[p], lb=0.0) for p in range(n)]
    v = m.addMVar(n, lb=-GRB.INFINITY)
    for p in range(n):
        u = a[p] + sum(P[p][k] @ lam[k] for k in range(n) if k != p)
        m.addConstr(lam[p].sum() == 1)
        for s in range(sizes[p]):
            if s in support[p]:
                m.addConstr(u[s] == v[p])
            else:
                m.addConstr(u[s] <= v[p])
                lam[p][s].UB = 0.0
    m.optimize()
    if m.Status != GRB.OPTIMAL:
        return None
    return [np.maximum(lam[p].X, 0) / np.maximum(lam[p].X, 0).sum() for p in range(n)]


def solve_polymatrix_mip(a, P, sizes, welfare=False, time_limit=60.0, start=None):
    """The polymatrix LCP as a Gurobi MIP (SOS1).  welfare=True maximises
    social welfare over all equilibria of the restricted game; at an
    equilibrium player p's payoff equals v_p, so the objective sum_p v_p is
    linear."""
    import gurobipy as gp
    from gurobipy import GRB
    from .oracle import env
    n = len(sizes)
    m = gp.Model(env=env())
    m.Params.Threads = 1
    m.Params.FeasibilityTol = 1e-9
    m.Params.IntFeasTol = 1e-9
    m.Params.TimeLimit = time_limit
    lam = [m.addMVar(sizes[p], lb=0.0, ub=1.0) for p in range(n)]
    v = m.addMVar(n, lb=-GRB.INFINITY)
    for p in range(n):
        u = a[p] + sum(P[p][k] @ lam[k] for k in range(n) if k != p)
        sl = m.addMVar(sizes[p], lb=0.0)
        m.addConstr(lam[p].sum() == 1)
        m.addConstr(v[p] - u == sl)
        for s in range(sizes[p]):
            m.addSOS(GRB.SOS_TYPE1, [lam[p][s].item(), sl[s].item()])
    if welfare:
        m.setObjective(v.sum(), GRB.MAXIMIZE)
    if start is not None:            # MIP start from a known equilibrium
        for p in range(n):
            lam[p].Start = start[p]
            u0 = a[p] + sum(P[p][k] @ start[k] for k in range(n) if k != p)
            v[p].Start = float(u0.max())
    m.optimize()
    if m.SolCount == 0:
        raise RuntimeError("restricted game: all methods failed")
    return [np.maximum(lam[p].X, 0) / np.maximum(lam[p].X, 0).sum() for p in range(n)]


def solve_polymatrix(a, P, sizes, tol=1e-9):
    """Equilibrium of a polymatrix game: Lemke -> exact polish LP on the
    support -> MIP fallback.  Returns (probs, pivots, method)."""
    n = len(sizes)
    scale = max(1.0, max(np.abs(x).max() for x in a))

    def reg_of(pr):
        return max(_utils(a, P, pr, p).max() - pr[p] @ _utils(a, P, pr, p) for p in range(n))

    probs, piv = None, 0
    # perturbed float Lemke + exact support polish; a few independent retries
    for attempt, eps in enumerate((1e-7, 1e-6, 1e-5, 1e-8)):
        try:
            pr, piv2 = solve_polymatrix_lemke(a, P, sizes, exact=False, perturb=eps, seed=attempt)
            piv += piv2
        except (RayTermination, RuntimeError):
            continue
        sup = [set(np.where(pr[p] > 1e-12)[0]) for p in range(n)]
        pol = polish_linsolve(a, P, sizes, sup)
        if pol is not None and reg_of(pol) <= tol * scale:
            return pol, piv, "lemke_perturbed+linsolve" if attempt == 0 else "lemke_perturbed_retry"
        pol = polish(a, P, sizes, sup)
        if pol is not None and reg_of(pol) <= tol * scale:
            return pol, piv, "lemke_perturbed+polish"
    try:                                    # fast path: floating-point Lemke
        probs, piv = solve_polymatrix_lemke(a, P, sizes, exact=False)
        if reg_of(probs) <= tol * scale:
            return probs, piv, "lemke"
    except (RayTermination, RuntimeError):
        pass
    try:                                    # exact integer pivoting (small games only)
        if sum(sizes) > 150:
            raise RuntimeError("too large for exact pivoting")
        probs, piv2 = solve_polymatrix_lemke(a, P, sizes, exact="auto")
        piv += piv2
        if reg_of(probs) <= tol * scale:
            return probs, piv, "lemke_exact"
    except (RayTermination, RuntimeError):
        pass
    if probs is None:
        if sum(sizes) > 150:
            raise RuntimeError("restricted game too large for the MIP fallback")
        return solve_polymatrix_mip(a, P, sizes), piv, "mip"
    sup = [set(np.where(probs[p] > 1e-9)[0]) for p in range(n)]
    pol = polish(a, P, sizes, sup)
    if pol is not None:
        return pol, piv, "lemke+polish"
    if sum(sizes) > 150:
        raise RuntimeError("restricted game too large for the MIP fallback")
    return solve_polymatrix_mip(a, P, sizes), piv, "mip"


def solve_polymatrix_lemke(a, P, sizes, exact="auto", perturb=0.0, seed=0):
    """Nash equilibrium of a polymatrix game (maximisation) via Lemke.
    exact: True -> integer pivoting (requires integral data), False -> float,
    'auto' -> integer pivoting when the data are integral.
    Returns list of probability vectors and the pivot count."""
    n = len(sizes)
    off = np.concatenate([[0], np.cumsum(sizes)])
    N = int(off[-1])
    B = np.zeros((N, N))
    for p in range(n):
        rp = slice(off[p], off[p + 1])
        # fold own term into the diagonal block (sum_s lambda_ps = 1)
        B[rp, rp] = -a[p][:, None] * np.ones((1, sizes[p]))
        for k in range(n):
            if k != p:
                B[rp, off[k]:off[k + 1]] = -P[p][k]
    # shift every block so all entries are >= 1 (adds a constant to p's cost)
    for p in range(n):
        rp = slice(off[p], off[p + 1])
        for k in range(n):
            blk = B[rp, off[k]:off[k + 1]]
            B[rp, off[k]:off[k + 1]] = blk - blk.min() + 1.0
    E = np.zeros((N, n))
    for p in range(n):
        E[off[p]:off[p + 1], p] = 1.0
    q = np.concatenate([np.zeros(N), -np.ones(n)])
    integral = np.allclose(B, np.round(B), atol=1e-9, rtol=0)
    if exact is True or (exact == "auto" and integral):
        # integral data (e.g. integer game data, binary strategies): exact pivoting
        M = np.block([[np.round(B), -E], [E.T, np.zeros((n, n))]]).astype(np.int64)
        zf, piv = lemke_exact(M, q.astype(np.int64))
        lam = np.array([float(v) for v in zf[:N]])
    else:
        scale = max(1.0, np.abs(B).max())
        M = np.block([[B / scale, -E], [E.T, np.zeros((n, n))]])
        if perturb > 0:     # break degeneracy of the q_lambda = 0 rows
            q = q.copy()
            q[:N] = perturb * np.random.default_rng(seed).random(N)
        from .lemke_nb import lemke_nb     # compiled; same pivot path as lemke()
        z, piv, _ = lemke_nb(M, q, np.zeros(len(q), bool))
        lam = z[:N]
    probs = []
    for p in range(n):
        w = lam[off[p]:off[p + 1]].copy()
        w[w < 1e-13] = 0.0
        probs.append(w / w.sum())
    return probs, piv


# ---------------------------------------------------------------------------
# Warm-started Lemke
# ---------------------------------------------------------------------------
def lemke_from_basis(M, q, zbasic, max_pivots=None, tol=1e-11):
    """Lemke's method started from an arbitrary complementary basis.

    zbasic[i] = True means z_i (else w_i) is basic in the starting basis B.
    The covering vector is chosen as d = B 1, i.e. all ones *in the starting
    tableau*, so z0 enters exactly as in a cold start but from B instead of I.
    With zbasic all False this is the textbook method.  Returns
    (z, pivots, zbasic_final).  Raises RayTermination / RuntimeError /
    LinAlgError on failure (callers fall back to a cold start)."""
    M = np.asarray(M, float)
    q = np.asarray(q, float)
    N = len(q)
    zbasic = np.asarray(zbasic, bool)
    if max_pivots is None:
        max_pivots = 200 * N + 5000
    A = np.hstack([np.eye(N), -M])                 # columns: w (0..N-1), z (N..2N-1)
    basis = [N + i if zbasic[i] else i for i in range(N)]
    Bm = A[:, basis]
    rhs_and_A = np.linalg.solve(Bm, np.hstack([A, q[:, None]]))
    xB = rhs_and_A[:, -1]
    if np.all(xB >= -tol):
        z = np.zeros(N)
        for i, var in enumerate(basis):
            if var >= N:
                z[var - N] = max(xB[i], 0.0)
        return z, 0, zbasic.copy()
    Z0, RHS = 2 * N, 2 * N + 1
    T = np.hstack([rhs_and_A[:, :2 * N], -np.ones((N, 1)), xB[:, None]])
    Binv_cols = np.linalg.solve(Bm, np.eye(N))     # for the lexicographic rule
    T = np.hstack([T, Binv_cols])                  # extra columns carried along
    LEX0 = 2 * N + 2

    def pivot(r, col):
        T[r] /= T[r, col]
        colv = T[:, col].copy()
        colv[r] = 0.0
        T[:] -= np.outer(colv, T[r])
        basis[r] = col

    def lex_min_ratio(col):
        a = T[:, col]
        cand = np.where(a > tol)[0]
        if cand.size == 0:
            return None
        for key in [RHS] + list(range(LEX0, LEX0 + N)):
            ratios = T[cand, key] / a[cand]
            mn = ratios.min()
            cand = cand[ratios <= mn + 1e-12 * max(1.0, abs(mn))]
            if cand.size == 1:
                break
        return int(cand[0])

    r = int(np.argmin(xB))
    leaving = basis[r]
    pivot(r, Z0)
    pivots = 1
    while pivots < max_pivots:
        entering = leaving + N if leaving < N else leaving - N
        r = lex_min_ratio(entering)
        if r is None:
            raise RayTermination("secondary ray")
        leaving = basis[r]
        pivot(r, entering)
        pivots += 1
        if leaving == Z0:
            z = np.zeros(N)
            zb = np.zeros(N, bool)
            for i, var in enumerate(basis):
                if N <= var < 2 * N:
                    z[var - N] = max(T[i, RHS], 0.0)
                    zb[var - N] = True
            return z, pivots, zb
    raise RuntimeError("Lemke (warm): pivot limit")


def lemke_revised(M, q, zbasic, max_pivots=None, tol=1e-11, refactor=200):
    """Same method and pivoting rule as lemke_from_basis, in revised form: only
    B^{-1} (N x N) and x_B are kept, so a pivot costs one mat-vec for the
    entering column plus one rank-1 update of B^{-1}, instead of a rank-1
    update of the whole (N x 4N) tableau.  B^{-1} is refactorised every
    `refactor` pivots to bound drift.  Returns (z, pivots, zbasic_final)."""
    M = np.asarray(M, float)
    q = np.asarray(q, float)
    N = len(q)
    zbasic = np.asarray(zbasic, bool)
    if max_pivots is None:
        max_pivots = 200 * N + 5000
    basis = [N + i if zbasic[i] else i for i in range(N)]
    Z0 = 2 * N

    def col(var, d):
        if var < N:
            v = np.zeros(N); v[var] = 1.0
            return v
        if var < 2 * N:
            return -M[:, var - N]
        return -d

    B = np.column_stack([col(v, None) for v in basis])
    Binv = np.linalg.inv(B)
    xB = Binv @ q
    if np.all(xB >= -tol):
        z = np.zeros(N)
        for i, var in enumerate(basis):
            if var >= N:
                z[var - N] = max(xB[i], 0.0)
        return z, 0, zbasic.copy()
    d = B @ np.ones(N)                    # covering vector: all ones in the starting tableau

    def lex_min_ratio(a):
        cand = np.where(a > tol)[0]
        if cand.size == 0:
            return None
        ratios = xB[cand] / a[cand]
        mn = ratios.min()
        cand = cand[ratios <= mn + 1e-12 * max(1.0, abs(mn))]
        j = 0
        while cand.size > 1 and j < N:
            ratios = Binv[cand, j] / a[cand]
            mn = ratios.min()
            cand = cand[ratios <= mn + 1e-12 * max(1.0, abs(mn))]
            j += 1
        return int(cand[0])

    def pivot(r, a, var):
        nonlocal Binv, xB
        piv_row = Binv[r] / a[r]
        xr = xB[r] / a[r]
        Binv -= np.outer(a, piv_row)
        xB -= a * xr
        Binv[r] = piv_row
        xB[r] = xr
        basis[r] = var

    a = Binv @ col(Z0, d)                 # = -1 in every row
    r = int(np.argmin(xB))
    leaving = basis[r]
    pivot(r, a, Z0)
    pivots = 1
    while pivots < max_pivots:
        entering = leaving + N if leaving < N else leaving - N
        a = Binv @ col(entering, d)
        r = lex_min_ratio(a)
        if r is None:
            raise RayTermination("secondary ray")
        leaving = basis[r]
        pivot(r, a, entering)
        pivots += 1
        if pivots % refactor == 0:
            Bm = np.column_stack([col(v, d) for v in basis])
            Binv = np.linalg.inv(Bm)
            xB = Binv @ q
        if leaving == Z0:
            z = np.zeros(N)
            zb = np.zeros(N, bool)
            for i, var in enumerate(basis):
                if N <= var < 2 * N:
                    z[var - N] = max(xB[i], 0.0)
                    zb[var - N] = True
            return z, pivots, zb
    raise RuntimeError("Lemke (revised): pivot limit")


def polymatrix_lcp(a, P, sizes):
    """(M, q) of the polymatrix LCP, float-scaled, variables (lambda, v)."""
    n = len(sizes)
    off = np.concatenate([[0], np.cumsum(sizes)]).astype(int)
    N = int(off[-1])
    B = np.zeros((N, N))
    for p in range(n):
        rp = slice(off[p], off[p + 1])
        B[rp, rp] = -a[p][:, None] * np.ones((1, sizes[p]))
        for k in range(n):
            if k != p:
                B[rp, off[k]:off[k + 1]] = -P[p][k]
    for p in range(n):
        rp = slice(off[p], off[p + 1])
        for k in range(n):
            blk = B[rp, off[k]:off[k + 1]]
            B[rp, off[k]:off[k + 1]] = blk - blk.min() + 1.0
    B /= max(1.0, np.abs(B).max())
    E = np.zeros((N, n))
    for p in range(n):
        E[off[p]:off[p + 1], p] = 1.0
    M = np.block([[B, -E], [E.T, np.zeros((n, n))]])
    q = np.concatenate([np.zeros(N), -np.ones(n)])
    return M, q, off


class WarmPolymatrix:
    """Solves a sequence of growing/shrinking restricted polymatrix games,
    warm-starting Lemke from the previous complementary basis.

    Strategies are identified by stable keys (p, j) so the basis carries over
    when strategies are added (new ones start with w basic, i.e. unused) or
    removed.  Every warm result is polished by support equalisation and
    checked; on any failure it falls back to the cold-start chain."""

    def __init__(self, perturb=1e-7, seed=0):
        self.zb = {}          # key -> bool (z basic)
        self.perturb = perturb
        self.rng = np.random.default_rng(seed)
        self.stats = dict(warm_ok=0, warm_fail=0, warm_pivots=0)

    def solve(self, a, P, sizes, keys, tol=1e-9):
        """keys[p] = list of stable ids of the strategies in a[p]."""
        n = len(sizes)
        M, q, off = polymatrix_lcp(a, P, sizes)
        N = int(off[-1])
        allkeys = [("l", p, j) for p in range(n) for j in keys[p]] + [("v", p) for p in range(n)]
        zb0 = np.array([self.zb.get(k, False) for k in allkeys])
        qq = q.copy()
        qq[:N] = self.perturb * self.rng.random(N)
        scale = max(1.0, max(np.abs(x).max() for x in a))

        def reg_of(pr):
            return max(_utils(a, P, pr, p).max() - pr[p] @ _utils(a, P, pr, p) for p in range(n))

        tries = [zb0] if zb0.any() else []    # no previous basis (first call): start cold
        tries.append(np.zeros(N + n, bool))   # identity basis = textbook cold start (d = 1)
        for zbt in tries:
            res = self._try(M, qq, zbt, a, P, sizes, off, n, N, allkeys, reg_of, tol, scale)
            if res is not None:
                return res
        self.stats["warm_fail"] += 1
        if N > 150:
            # large restricted game: the cold chain is too expensive; let the
            # caller take an inexact step instead
            raise RuntimeError("warm and cold Lemke failed on a large restricted game")
        probs, piv, meth = solve_polymatrix(a, P, sizes, tol)
        zb = {}
        for p in range(n):
            for jj, j in enumerate(keys[p]):
                zb[("l", p, j)] = bool(probs[p][jj] > 1e-12)
            zb[("v", p)] = True
        self.zb = zb
        return probs, piv, meth

    def _try(self, M, qq, zb0, a, P, sizes, off, n, N, allkeys, reg_of, tol, scale):
        try:
            cap = 20 * len(qq) + 1000 if zb0.any() else 60 * len(qq) + 2000   # short leashes; inexact step otherwise
            from .lemke_nb import lemke_nb     # compiled; same pivot path as lemke_from_basis
            z, piv, zbf = lemke_nb(M, qq, zb0, max_pivots=cap)
            lam = z[:N]
            sup = [set(np.where(lam[off[p]:off[p + 1]] > 1e-12)[0]) for p in range(n)]
            pol = polish_linsolve(a, P, sizes, sup)
            if pol is None:
                pol = polish(a, P, sizes, sup)
            if pol is not None and reg_of(pol) <= tol * scale:
                self.zb = dict(zip(allkeys, zbf))
                self.stats["warm_ok"] += 1
                self.stats["warm_pivots"] += piv
                return pol, piv, "warm" if zb0.any() else "cold"
            self.stats["fail_polish"] = self.stats.get("fail_polish", 0) + 1
        except RayTermination:
            self.stats["fail_ray"] = self.stats.get("fail_ray", 0) + 1
        except (np.linalg.LinAlgError, ArithmeticError):
            self.stats["fail_singular"] = self.stats.get("fail_singular", 0) + 1
        except RuntimeError:
            self.stats["fail_pivlimit"] = self.stats.get("fail_pivlimit", 0) + 1
        return None


# ---------------------------------------------------------------------------
# First-order support guessing + exact tight-set polish
# ---------------------------------------------------------------------------
def _flat(a, P, sizes):
    n = len(sizes)
    off = np.concatenate([[0], np.cumsum(sizes)]).astype(int)
    N = int(off[-1])
    Pf = np.zeros((N, N))
    for p in range(n):
        for k in range(n):
            if k != p:
                Pf[off[p]:off[p + 1], off[k]:off[k + 1]] = P[p][k]
    return np.concatenate(a), Pf, off


def fo_equilibrium(a, P, sizes, init=None, iters=3000, seed=0):
    """Optimistic multiplicative weights on the polymatrix game.  Returns the
    last and the averaged iterates (flat), and the flat payoff data."""
    af, Pf, off = _flat(a, P, sizes)
    n = len(sizes)
    N = len(af)
    scale = max(1e-9, np.abs(Pf).max() * 1.0 + np.abs(af).max())
    eta = 2.0 / scale
    if init is None:
        lam = np.concatenate([np.full(s, 1.0 / s) for s in sizes])
    else:
        lam = np.maximum(init, 1e-6)
        for p in range(n):
            lam[off[p]:off[p + 1]] /= lam[off[p]:off[p + 1]].sum()
    logw = np.log(lam)
    u_prev = af + Pf @ lam
    avg = np.zeros(N)
    for t in range(iters):
        u = af + Pf @ lam
        logw += eta * (2 * u - u_prev)            # optimistic step
        u_prev = u
        for p in range(n):
            sl = slice(off[p], off[p + 1])
            m = logw[sl].max()
            logw[sl] -= m
            e = np.exp(logw[sl])
            lam[sl] = e / e.sum()
        if t >= iters // 2:
            avg += lam
    avg /= iters - iters // 2
    return lam, avg, af, Pf, off


def polish_tight(a, P, sizes, tight, time_limit=30.0):
    """Exact LP: sum lam_p = 1, lam >= 0, lam = 0 off the tight sets,
    u_p(s) = v_p on tight sets, u_p(s) <= v_p elsewhere.  Any feasible point
    is an equilibrium of the restricted game."""
    import gurobipy as gp
    from gurobipy import GRB
    from .oracle import env
    n = len(sizes)
    af, Pf, off = _flat(a, P, sizes)
    N = len(af)
    T = np.zeros(N, bool)
    for p in range(n):
        T[off[p] + np.asarray(sorted(tight[p]), int)] = True
    m = gp.Model(env=env())
    m.Params.Threads = 1
    m.Params.FeasibilityTol = 1e-9
    m.Params.TimeLimit = time_limit
    lam = m.addMVar(N, lb=0.0, ub=np.where(T, 1.0, 0.0))
    v = m.addMVar(n, lb=-GRB.INFINITY)
    E = np.zeros((N, n))
    for p in range(n):
        E[off[p]:off[p + 1], p] = 1.0
    u = Pf @ lam + af
    m.addConstr(E.T @ lam == 1)
    if T.any():
        m.addConstr(Pf[T] @ lam + af[T] == E[T] @ v)
    if (~T).any():
        m.addConstr(Pf[~T] @ lam + af[~T] <= E[~T] @ v)
    m.optimize()
    if m.Status != GRB.OPTIMAL:
        return None
    x = np.maximum(lam.X, 0)
    return [x[off[p]:off[p + 1]] / x[off[p]:off[p + 1]].sum() for p in range(n)]


def solve_polymatrix_fo(a, P, sizes, init=None, tol=1e-9, iters=3000):
    """First-order guess of the tight sets, then exact LP polish.  Returns
    probs or None."""
    n = len(sizes)
    lam, avg, af, Pf, off = fo_equilibrium(a, P, sizes, init, iters)
    scale = max(1.0, np.abs(af).max(), np.abs(Pf).max())
    for x in (lam, avg):
        u = af + Pf @ x
        for delta in (1e-6, 1e-4, 1e-3, 1e-2, 3e-2):
            tight = []
            for p in range(n):
                up = u[off[p]:off[p + 1]]
                tight.append(set(np.where(up >= up.max() - delta * scale)[0]))
            pr = polish_tight(a, P, sizes, tight)
            if pr is not None:
                reg = max(_utils(a, P, pr, p).max() - pr[p] @ _utils(a, P, pr, p) for p in range(n))
                if reg <= tol * scale:
                    return pr
    return None
