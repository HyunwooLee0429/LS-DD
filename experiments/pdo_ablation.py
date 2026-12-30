"""What separates PDO from SGM besides the restricted-game solver?

    python3 experiments/pdo_ablation.py <out.csv> <time_limit>

PDO differs from SGM in four ways: (1) the restricted game is solved by Lemke instead of support
enumeration; (2) it starts from three rounds of best-response dynamics instead of one best response
per player; (3) it adds a best response for every player with positive regret instead of one player
per iteration; (4) it prunes unused strategies (active set).  This script switches (2)-(4) off one
at a time and all together.  'sgm_like' keeps only (1): SGM's strategy generation with the Lemke
restricted solver.  Instances: the 70 CnP instances and four scaling classes."""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "code"))
import csv, glob
from ipgsolve import load_carvalho, solve_pdo
from ipgsolve.game import knapsack_game
from ipgsolve.verify import certify
from scale_instances import make
import envinfo

out, tl = sys.argv[1], float(sys.argv[2])
VARIANTS = {
    "pdo": {},
    "no_brd_start": dict(brd_rounds=0),
    "one_player_per_iter": dict(add_all=False),
    "no_active_set": dict(prune_after=None),
    "sgm_like": dict(brd_rounds=0, add_all=False, prune_after=None),
}
files = sorted(glob.glob("instances/cnp70/*.npy"), key=lambda f: tuple(int(t) for t in os.path.basename(f)[5:-4].split("_")))
games = [lambda f=f: load_carvalho(f) for f in files]
games += [lambda c=c: make(*c) for c in [("kp", n, m, 1, ins) for n, m in [(2, 200), (3, 100), (5, 50), (10, 50)]
                                         for ins in range(1, 11)]]
envinfo.write(out, time_limit=tl, solver="PDO ablation", variants={k: str(v) for k, v in VARIANTS.items()})
solve_pdo(knapsack_game(2, 5, 1, 10, 0), time_limit=10)          # untimed warm-up
from ipgsolve.lemke_nb import warmup; warmup()                   # ... and load the compiled Lemke
with open(out, "w", newline="") as fh:
    w = csv.writer(fh)
    w.writerow(["instance", "n", "m", "variant", "status", "time", "iters", "certified", "max_regret", "strategies"])
    for mk in games:
        g = mk()
        for name, kw in VARIANTS.items():
            try:
                r = solve_pdo(g, time_limit=tl, **kw)
                c = certify(g, r.profile) if r.status == "NE" else None
                row = [g.name, g.n, g.dim(0), name, r.status, f"{r.time:.4f}", r.iters, c["ok"] if c else "",
                       f"{c['max_regret']:.1e}" if c else "", sum(r.stats.get("sample_sizes", []))]
            except Exception as e:
                row = [g.name, g.n, g.dim(0), name, "error:" + type(e).__name__ + ":" + str(e)[:60], "", "", "", "", ""]
            w.writerow(row); fh.flush(); print(row, flush=True)
envinfo.finish(out)
