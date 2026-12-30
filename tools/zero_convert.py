"""Convert an ipgsolve Game to the text format read by tools/zero/zero_ipg.cpp.

    python3 tools/zero_convert.py instances/cnp70/Game_2_20_1.npy out.txt [--native prefix]

The driver builds ZERO's own IP_Param objects from it (and, with --save-zero, writes ZERO's
native instance files).  Sign convention: ipgsolve players maximise
c_p.x_p + sum_k x_k^T Q[p][k] x_p; ZERO players minimise c^T y + (C x)^T y with x the
concatenation of the other players' variables, so the driver negates c and C, with
C_p = [Q[p][k]^T]_{k != p} (m_p rows).  Correctness is checked end to end: every ZERO
equilibrium is certified on the original Game by verify.certify (experiments/zero_bench.py)."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "code"))
import numpy as np


def write_zero_text(game, path):
    n = game.n
    with open(path, "w") as fh:
        fh.write(f"{n}\n")
        for p in range(n):
            m = game.dim(p)
            if not np.all(game.integer[p]):
                raise NotImplementedError("the driver declares every variable integer")
            A = np.asarray(game.A[p], float).reshape(-1, m)
            C = np.hstack([np.asarray(game.Q[p][k], float).T for k in range(n) if k != p])
            ub = np.where(np.isfinite(game.ub[p]), game.ub[p], 1e20)
            fh.write(f"{m} {A.shape[0]}\n")
            fh.write(" ".join(repr(float(v)) for v in game.c[p]) + "\n")
            fh.write(f"C {C.shape[1]}\n")
            for row in C:
                fh.write(" ".join(repr(float(v)) for v in row) + "\n")
            for row in A:
                fh.write(" ".join(repr(float(v)) for v in row) + "\n")
            fh.write(" ".join(repr(float(v)) for v in game.b[p]) + "\n")
            fh.write(" ".join(repr(float(v)) for v in game.lb[p]) + "\n")
            fh.write(" ".join(repr(float(v)) for v in ub) + "\n")


if __name__ == "__main__":
    from ipgsolve import load_carvalho
    write_zero_text(load_carvalho(sys.argv[1]), sys.argv[2])
