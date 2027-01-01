"""Run the original SGM / m-SGM code (github.com/mxmmargarida/IPG, patched by tools/sgm/sgm.patch)
on ONE instance and write its result as JSON.  Run in a fresh process by experiments/sgm_bench.py.

    python3 tools/sgm/sgm_worker.py <instance> <msgm|sgm> <out.json>

<instance> is an .npy file in the SGM format, or scale:<fam>,<n>,<m>,<r>,<ins> for a generated game
(experiments/scale_instances.py).  SGM_DIR points at the patched SGM checkout; SGM_TIME_LIMIT is
read by the patched code."""
import io, json, os, sys, time, contextlib
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.environ.get("SGM_DIR", os.path.expanduser("~/src/IPG")))
import numpy as np
from Instances import Game
import Compute_NE as CNE

inst, variant, out = sys.argv[1], sys.argv[2], sys.argv[3]
if inst.startswith("scale:"):
    sys.path.insert(0, os.path.join(HERE, "..", "..", "experiments"))
    sys.path.insert(0, os.path.join(HERE, "..", "..", "code"))
    from scale_instances import make
    fam, n, m, r, ins = inst[6:].split(",")
    g = make(fam, int(n), int(m), int(r), int(ins))
    G = Game("empty")
    G.Create(g.n, [g.dim(p) for p in range(g.n)], [0] * g.n, [g.A[p].shape[0] for p in range(g.n)],
             [np.asarray(g.c[p]) for p in range(g.n)], [[np.asarray(g.Q[p][k]) for k in range(g.n)] for p in range(g.n)],
             [np.asarray(g.A[p]) for p in range(g.n)], [np.asarray(g.b[p]) for p in range(g.n)])
else:
    G = Game("empty")
    G.Read_Game(inst)
MAX_ITER = 10 ** 9           # the published run files use 50; we let the time limit decide
t0 = time.perf_counter()
with contextlib.redirect_stdout(io.StringIO()):
    if variant == "msgm":
        ne, profits, S, count, numb_back, cpu = CNE.IterativeSG(G, MAX_ITER)
    else:
        ne, profits, S, count, cpu = CNE.IterativeSG_NOT_DFS(G, MAX_ITER)
        numb_back = 0
wall = time.perf_counter() - t0
json.dump(dict(ne=[float(v) for v in ne], profits=[float(v) for v in profits],
               S=[[np.asarray(s, float).tolist() for s in Sp] for Sp in S],
               iterations=int(count), backtracks=int(numb_back), sgm_cpu_time=float(cpu), wall=wall,
               found=bool(profits)), open(out, "w"))
