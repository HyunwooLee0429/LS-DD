"""Replay the 30 paired CnP runs without ipgsolve or Gurobi. Run from the repository root.
The best-response check is exact on reconstructed profiles. Bounds are solver data.
"""
import csv
from bisect import bisect_right
from fractions import Fraction as F
from hashlib import sha256
from itertools import accumulate
import json
from pathlib import Path
from statistics import mean

import numpy as np

OUT = Path("results/endpoints")
CLASSES = ("3_10", "2_20", "3_20")


def require(test, message):
    if not test:
        raise ValueError(message)


def read(path, n, m):
    with path.open("rb") as f:
        data = [np.load(f, allow_pickle=False) for _ in range(8)]
    players, binary, cont, rows, c, q, a, b = data
    require(players == n and np.all(binary == m) and np.all(cont == 0)
            and np.all(rows == 1), "expected single-row binary instances")
    require(all(np.array_equal(t, t.astype(int)) for t in data), "integer data required")
    require(all(not q[i, i].any() for i in range(n)), "own term must be zero")
    return [t.astype(int).tolist() for t in (c, q, a[:, 0], b[:, 0])]


def dot(x, y):
    return sum(i*j for i, j in zip(x, y, strict=True))


def halves(weights, rewards):
    pairs = [(0, 0)]
    for w, r in zip(weights, rewards, strict=True):
        pairs += [(t+w, v+r) for t, v in pairs]
    return pairs


def best(a, b, g):
    # Every binary vector is a left/right pair. For each left half the feasible
    # right halves form a prefix after sorting by weight, even for signed weights.
    k = len(a)//2
    right = sorted(halves(a[k:], g[k:]))
    weights, values = zip(*right)
    prefix = list(accumulate(values, max))
    return max(prefix[j-1]+v for t, v in halves(a[:k], g[:k])
               if (j := bisect_right(weights, b-t)) > 0)


def solve(rows, target):
    """Rational row reduction. For a free coordinate try a nearby rational."""
    rows = [list(map(F, row)) for row in rows]
    pivots = []
    for j in range(len(target)):
        r = len(pivots)
        k = next((i for i in range(r, len(rows)) if rows[i][j]), None)
        if k is None:
            continue
        rows[k], rows[r] = rows[r], rows[k]
        rows[r] = [v/rows[r][j] for v in rows[r]]
        for i, row in enumerate(rows):
            if i != r and row[j]:
                rows[i] = [x-row[j]*y for x, y in zip(row, rows[r])]
        pivots.append(j)
    require(all(not row[-1] for row in rows[len(pivots):]), "inconsistent support")
    x = [F(0) if j in pivots else F(v).limit_denominator(1000000)
         for j, v in enumerate(target)]
    for j, row in zip(pivots, rows):
        x[j] = row[-1]-dot(row[:-1], x)
    return x


def replay(data, rec):
    c, q, a, b = data
    n, m = len(c), len(c[0])
    S, w = rec["support"], rec["probs"]
    require(len(S) == len(w) == n, "wrong player count")
    for p in range(n):
        require(abs(sum(w[p])-1) <= 1e-9 and min(w[p]) >= 0, "bad probabilities")
        for s, t in zip(S[p], w[p], strict=True):
            require(len(s) == m and all(x in (0, 1) for x in s)
                    and dot(a[p], s) <= b[p], "bad strategy")
    S = [[list(map(int, s)) for s in player] for player in S]
    ids = [(p, j) for p in range(n) for j in range(len(S[p]))]
    # Marginal effect of opponent k's strategy j on each item of player p.
    effect = [[tuple(dot(S[k][j], col) for col in zip(*q[p][k]))
               for k, j in ids] for p in range(n)]

    def evaluate(x):
        pay, regrets = [], []
        for p in range(n):
            g = [c[p][i]+dot(x, col) for i, col in enumerate(zip(*effect[p]))]
            u = sum(t*dot(g, S[k][j]) for t, (k, j) in zip(x, ids) if k == p)
            pay.append(u)
            regrets.append(best(a[p], b[p], g)-u)
        return sum(pay), regrets

    raw = [w[p][j] for p, j in ids]
    value, regrets = evaluate(raw)
    require(abs(value-rec["welfare"]) < 1e-6 and max(map(abs, regrets)) <= 1e-6,
            "numerical check failed")
    # Normalization and indifference on the positive support give linear equations.
    equations = []
    for p in range(n):
        equations.append([int(k == p) for k, j in ids]+[1])
        base = S[p][w[p].index(max(w[p]))]
        for j, s in enumerate(S[p]):
            if w[p][j] <= 1e-8:
                equations.append([int((k, i) == (p, j)) for k, i in ids]+[0])
            elif s != base:
                d = [x-y for x, y in zip(s, base)]
                equations.append([dot(d, v) for v in effect[p]]+[-dot(d, c[p])])
    x = solve(equations, raw)
    require(min(x) >= 0 and all(dot(eq[:-1], x) == eq[-1] for eq in equations),
            "invalid reconstructed distribution")
    exact, rho = evaluate(x)
    require(all(v == 0 for v in rho) and abs(float(exact)-value) <= 1e-5,
            f"failed reconstruction {exact} {value} {rho}")
    return value, max(0., *regrets), exact, [str(t) for t in x]


def audit(name, n, m):
    src = Path("instances/cnp70") / (name+".npy")
    data = read(src, n, m)
    row, proof, exact = {"instance": name}, {}, {}
    for sense, label in [("SW", "max"), ("minSW", "min")]:
        rec = json.loads((OUT / f"{name}_{sense}.json").read_text())
        require(rec["sha256"] == sha256(src.read_bytes()).hexdigest()
                and rec["sense"] == sense and rec["instance"] == name, "input mismatch")
        t = rec["attempts"][-1]
        require(t["accepted"] and t["check"]["ok"] and t["solver_status"] in (2, 9),
                "unverified attempt")
        seed = replay(data, rec["start"])[0]
        v, r, z, x = replay(data, t)
        exact[label] = z
        sign = 1 if label == "max" else -1
        require(sign*t["bound"]+1e-5 >= max(sign*seed, sign*v, sign*float(z))
                and abs(t["welfare_claimed"]-v) <= 1e-5, "inconsistent bound")
        optimal = t["solver_status"] == 2
        if optimal:
            require(abs(t["bound"]-v) <= 1e-5, "open gap at optimal status")
        fields = dict(welfare=v, bound=t["bound"], status="OPTIMAL" if optimal else "TIME_LIMIT",
                      limit_s=rec["seconds"], optimizer_s=t["runtime"], regret=r,
                      attempts=len(rec["attempts"]), rational_welfare=str(z))
        row.update({f"{label}_{k}": val for k, val in fields.items()})
        proof[label] = dict(probabilities_in_support_order=x, welfare=str(z))
    diff = exact["max"]-exact["min"]
    require(diff >= 0, "reversed endpoints")
    row.update(absolute_difference=float(diff), rational_difference=str(diff),
               both_optimal=all(row[l+"_status"] == "OPTIMAL" for l in exact))
    return row, proof


if __name__ == "__main__":
    rows, proofs = [], {}
    for cls in CLASSES:
        for i in range(10):
            name = f"Game_{cls}_{i}"
            print(name, flush=True)
            row, proofs[name] = audit(name, *map(int, cls.split("_")))
            rows.append(row)
        group = rows[-10:]
        print(cls, "both optimal", sum(t["both_optimal"] for t in group),
              "different", sum(t["absolute_difference"] > 0 for t in group))
        for key in ("max_welfare", "min_welfare", "min_bound", "absolute_difference"):
            print(key, mean(t[key] for t in group))
    with (OUT/"paired.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    (OUT/"rational.json").write_text(json.dumps(proofs, indent=2)+"\n")
