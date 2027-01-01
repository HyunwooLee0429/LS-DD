"""Compiled (numba) revised Lemke: the same method and lexicographic pivoting rule as
lemke.lemke_from_basis / lemke.lemke_revised, with the pivot loop compiled to machine code.

Only B^{-1} (N x N) and x_B are kept; a pivot is one mat-vec for the entering column plus a
rank-1 update of B^{-1}.  B^{-1} is refactorised every `refactor` pivots.  Falls back to
lemke.lemke_revised when numba is not installed."""
from __future__ import annotations

import numpy as np

from .lemke import RayTermination

try:
    import numba
    HAVE_NUMBA = True
except ImportError:          # pragma: no cover
    HAVE_NUMBA = False

SOLVED, RAY, PIVLIMIT, BADPIVOT = 0, 1, 2, 3

if HAVE_NUMBA:
    @numba.njit(cache=True)
    def _col(M, d, var, N, out):
        for i in range(N):
            out[i] = 0.0
        if var < N:
            out[var] = 1.0
        elif var < 2 * N:
            for i in range(N):
                out[i] = -M[i, var - N]
        else:
            for i in range(N):
                out[i] = -d[i]

    @numba.njit(cache=True)
    def _core(M, q, zbasic, max_pivots, tol, refactor):
        N = q.shape[0]
        basis = np.empty(N, np.int64)
        for i in range(N):
            basis[i] = N + i if zbasic[i] else i
        B = np.zeros((N, N))
        c = np.empty(N)
        for i in range(N):
            _col(M, q, basis[i], N, c)          # d is unused for w / z columns
            B[:, i] = c
        Binv = np.linalg.inv(B)
        xB = Binv @ q
        z = np.zeros(N)
        zb = np.zeros(N, np.bool_)
        ok = True
        for i in range(N):
            if xB[i] < -tol:
                ok = False
        if ok:
            for i in range(N):
                if basis[i] >= N:
                    z[basis[i] - N] = max(xB[i], 0.0)
                    zb[basis[i] - N] = True
            return SOLVED, z, 0, zb
        d = B @ np.ones(N)                       # covering vector: all ones in the start tableau
        Z0 = 2 * N
        a = np.empty(N)
        col = np.empty(N)
        # first pivot: z0 enters, most negative x_B leaves
        _col(M, d, Z0, N, col)
        a[:] = Binv @ col
        r = 0
        for i in range(N):
            if xB[i] < xB[r]:
                r = i
        entering = Z0
        pivots = 0
        cand = np.empty(N, np.int64)
        while True:
            # pivot on (r, entering) with column a
            leaving = basis[r]
            ar = a[r]
            if abs(ar) <= tol:                   # ill-conditioned basis: no usable pivot element
                return BADPIVOT, z, pivots, zb
            piv_row = Binv[r, :] / ar
            xr = xB[r] / ar
            for i in range(N):
                if i != r and a[i] != 0.0:
                    ai = a[i]
                    for j in range(N):
                        Binv[i, j] -= ai * piv_row[j]
                    xB[i] -= ai * xr
            Binv[r, :] = piv_row
            xB[r] = xr
            basis[r] = entering
            pivots += 1
            if pivots % refactor == 0:
                for i in range(N):
                    _col(M, d, basis[i], N, c)
                    B[:, i] = c
                Binv = np.linalg.inv(B)
                xB = Binv @ q
            if leaving == Z0:
                for i in range(N):
                    if N <= basis[i] < 2 * N:
                        z[basis[i] - N] = max(xB[i], 0.0)
                        zb[basis[i] - N] = True
                return SOLVED, z, pivots, zb
            if pivots >= max_pivots:
                return PIVLIMIT, z, pivots, zb
            entering = leaving + N if leaving < N else leaving - N
            _col(M, d, entering, N, col)
            a[:] = Binv @ col
            # lexicographic minimum ratio test over (x_B, B^{-1}) / a
            nc = 0
            for i in range(N):
                if a[i] > tol:
                    cand[nc] = i
                    nc += 1
            if nc == 0:
                return RAY, z, pivots, zb
            mn = np.inf
            for t in range(nc):
                v = xB[cand[t]] / a[cand[t]]
                if v < mn:
                    mn = v
            thr = mn + 1e-12 * max(1.0, abs(mn))
            k = 0
            for t in range(nc):
                if xB[cand[t]] / a[cand[t]] <= thr:
                    cand[k] = cand[t]
                    k += 1
            nc = k
            j = 0
            while nc > 1 and j < N:
                mn = np.inf
                for t in range(nc):
                    v = Binv[cand[t], j] / a[cand[t]]
                    if v < mn:
                        mn = v
                thr = mn + 1e-12 * max(1.0, abs(mn))
                k = 0
                for t in range(nc):
                    if Binv[cand[t], j] / a[cand[t]] <= thr:
                        cand[k] = cand[t]
                        k += 1
                nc = k
                j += 1
            r = cand[0]


def lemke_nb(M, q, zbasic, max_pivots=None, tol=1e-11, refactor=200):
    """Drop-in for lemke.lemke_from_basis: returns (z, pivots, zbasic_final); raises
    RayTermination / RuntimeError (pivot limit) / LinAlgError (singular basis or a pivot element below
    tolerance) like the Python versions."""
    M = np.ascontiguousarray(M, float)
    q = np.ascontiguousarray(q, float)
    N = len(q)
    zbasic = np.asarray(zbasic, bool)
    if max_pivots is None:
        max_pivots = 200 * N + 5000
    if not HAVE_NUMBA:
        from .lemke import lemke_revised
        return lemke_revised(M, q, zbasic, max_pivots=max_pivots, tol=tol, refactor=refactor)
    st, z, piv, zb = _core(M, q, zbasic, int(max_pivots), float(tol), int(refactor))
    if st == RAY:
        raise RayTermination("secondary ray")
    if st == PIVLIMIT:
        raise RuntimeError("Lemke (numba): pivot limit")
    if st == BADPIVOT:
        raise np.linalg.LinAlgError("Lemke (numba): pivot element below tolerance")
    return z, piv, zb


def warmup():
    """Load (or compile) the machine code before anything is timed.  A game that best-response
    dynamics solve never calls Lemke, so a warm-up *solve* does not guarantee this."""
    M = np.array([[2.0, 1.0], [1.0, 2.0]])
    lemke_nb(M, np.array([-1.0, -1.0]), np.zeros(2, bool))
