"""From the repository root run python experiments/endpoints.py [workers] [seconds].
The budget is per optimizer invocation. Keep individual profiles for replay."""
import hashlib
import json
import platform
import sys
from multiprocessing import Pool
from pathlib import Path
from time import perf_counter

import gurobipy as gp
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code"))
from ipgsolve import load_carvalho, solve_pdo
from ipgsolve.dd_game import solve_dd_sd
from ipgsolve.verify import certify

OUT = Path("results/endpoints")
CLASSES = ("3_10", "2_20", "3_20")
GAMES = [f"Game_{cls}_{i}" for cls in CLASSES for i in range(10)]


def check(game, profile):
    c = certify(game, profile)
    value = sum(game.expected_payoff(p, profile) for p in range(game.n))
    assert np.isfinite(value) and np.isfinite(c["regret"]).all()
    return dict(welfare=value, check=c,
                support=[[s.tolist() for s in player] for player in profile.support],
                probs=[w.tolist() for w in profile.probs])


def run(job):
    name, sense, seconds = job
    src = Path(f"instances/cnp70/{name}.npy")
    g = load_carvalho(src)
    t = perf_counter()
    a = solve_pdo(g, time_limit=seconds)
    start_time = perf_counter() - t
    seed = check(g, a.profile)
    assert seed["check"]["ok"]
    record = dict(instance=name, sha256=hashlib.sha256(src.read_bytes()).hexdigest(),
                  sense=sense, seconds=seconds, start_time=start_time,
                  start=seed, attempts=[])
    for presolve in (-1, 0):
        r = solve_dd_sd(g, objective=sense, start=a.profile, reduce=True,
                        pi_bounds=True, time_limit=seconds, presolve=presolve)
        trial = dict(presolve=presolve, elapsed=r.time, **r.stats)
        record["attempts"].append(trial)
        if r.profile is not None:
            trial.update(check(g, r.profile))
        # Reject a missing/invalid incumbent or a bound contradicted by a
        # checked profile. Preserve the first attempt if presolve is retried.
        sign = 1 if sense == "SW" else -1
        valid = (trial["solver_status"] in (gp.GRB.OPTIMAL, gp.GRB.TIME_LIMIT)
                 and trial.get("check", {}).get("ok", False)
                 and abs(trial["welfare"] - trial["welfare_claimed"]) <= 1e-5
                 and trial["bound"] is not None
                 and sign*trial["bound"] + 1e-5 >=
                 max(sign*seed["welfare"], sign*trial["welfare"]))
        trial["accepted"] = bool(valid)
        if valid:
            break
    (OUT / f"{name}_{sense}.json").write_text(
        json.dumps(record, default=lambda z: z.item(), allow_nan=False) + "\n")
    print(name, sense, trial["solver_status"], trial.get("welfare"),
          trial["bound"], trial["runtime"], valid, flush=True)


if __name__ == "__main__":
    workers = int(sys.argv[1]) if len(sys.argv) > 1 else 8
    seconds = float(sys.argv[2]) if len(sys.argv) > 2 else 300
    OUT.mkdir(exist_ok=True, parents=True)
    (OUT / "environment.json").write_text(json.dumps(dict(
        python=sys.version, platform=platform.platform(), numpy=np.__version__,
        gurobi=gp.gurobi.version(), workers=workers, threads=1, seconds=seconds)))
    order = [27, 28, 21, 22, 23, 24, 25, 26, 20, 29]
    jobs = [(GAMES[j], "SW", seconds) for j in order[:2]]
    jobs += [(GAMES[j], "minSW", seconds) for j in order]
    jobs += [(GAMES[j], "SW", seconds) for j in order[2:]]
    jobs += [(name, s, seconds) for name in GAMES[:20] for s in ("SW", "minSW")]
    with Pool(workers) as pool:
        pool.map(run, jobs, chunksize=1)
