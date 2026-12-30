"""The certificate and the payoff conventions, against brute force.

 1. Non-diagonal interaction matrices: every benchmark instance has diagonal Q[p][k], so a transposed
    Q would go unnoticed there.  Here Q is dense and rectangular (players have different dimensions),
    and Game.gradient, the polymatrix blocks and verify.certify are compared with payoffs computed
    directly from the definition  u_p = c_p.x_p + sum_k x_k^T Q[p][k] x_p.
 2. Own-quadratic payoffs (-1/2 x^T Qown x): the expected payoff averages the own term over the
    support; certify must agree with enumeration over all joint pure profiles.
 3. certify rejects profiles that are not equilibria, ignores infeasible strategies that are not
    played, and rejects infeasible strategies that are.
 4. The compiled Lemke never raises anything but its documented exceptions on ill-conditioned bases.

Run from the family directory: python3 tests/test_certify.py"""
import itertools, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "code"))
import numpy as np
from ipgsolve import solve_pdo
from ipgsolve.game import Game, MixedProfile
from ipgsolve.lemke import polymatrix_payoffs, polymatrix_lcp, RayTermination
from ipgsolve.lemke_nb import lemke_nb
from ipgsolve.verify import certify


def random_game(seed, own=False):
    rng = np.random.default_rng(seed)
    dims = [int(d) for d in rng.integers(3, 7, size=int(rng.integers(2, 4)))]
    n = len(dims)
    c = [rng.integers(-20, 20, size=d).astype(float) for d in dims]
    Q = [[rng.integers(-15, 15, size=(dims[k], dims[p])).astype(float) if k != p else np.zeros((dims[p], dims[p]))
          for k in range(n)] for p in range(n)]
    A = [rng.integers(-5, 20, size=(1, d)).astype(float) for d in dims]
    b = [np.floor(0.6 * np.abs(A[p]).sum(axis=1)) for p in range(n)]
    Qown = None
    if own:
        Qown = []
        for d in dims:
            R = rng.integers(-3, 4, size=(d, d)).astype(float)
            Qown.append(R @ R.T)                      # symmetric positive semidefinite
    return Game(c, Q, A, b, [np.zeros(d) for d in dims], [np.ones(d) for d in dims],
                [np.ones(d, bool) for d in dims], name=f"T_{seed}", Qown=Qown)


def points(g, p):
    return [np.array(x) for x in itertools.product((0.0, 1.0), repeat=g.dim(p)) if g.is_feasible(p, np.array(x))]


def u_def(g, p, xs):
    """Payoff of player p at the pure profile xs, straight from the definition."""
    v = float(g.c[p] @ xs[p]) + sum(float(xs[k] @ g.Q[p][k] @ xs[p]) for k in range(g.n) if k != p)
    if g.Qown is not None:
        v -= 0.5 * float(xs[p] @ g.Qown[p] @ xs[p])
    return v


def brute_regret(g, prof):
    """max_p ( max_x E u_p(x, sigma_-p) - E u_p(sigma) ), expectations by enumerating joint supports."""
    X = [points(g, p) for p in range(g.n)]
    worst = -np.inf
    for p in range(g.n):
        others = [k for k in range(g.n) if k != p]
        joint = list(itertools.product(*[list(zip(prof.probs[k], prof.support[k])) for k in others]))

        def expect(x):
            tot = 0.0
            for combo in joint:
                w = float(np.prod([wk for wk, _ in combo]))
                xs = [None] * g.n
                xs[p] = x
                for k, (_, s) in zip(others, combo):
                    xs[k] = s
                tot += w * u_def(g, p, xs)
            return tot
        cur = sum(w * expect(s) for w, s in zip(prof.probs[p], prof.support[p]))
        worst = max(worst, max(expect(x) for x in X[p]) - cur)
    return worst


def test_conventions_and_certificate():
    mixed = 0
    for own in (False, True):
        for seed in range(40):
            g = random_game(seed, own)
            # gradient and polymatrix blocks against the definition
            rng = np.random.default_rng(seed)
            X = [points(g, p) for p in range(g.n)]
            xs = [X[p][int(rng.integers(len(X[p])))] for p in range(g.n)]
            for p in range(g.n):
                assert abs(g.payoff(p, xs) - u_def(g, p, xs)) < 1e-9
            S = [X[p][:4] for p in range(g.n)]
            a, P = polymatrix_payoffs(g, S)
            for p in range(g.n):
                for s in range(len(S[p])):
                    idx = [int(rng.integers(len(S[k]))) for k in range(g.n)]
                    idx[p] = s
                    val = a[p][s] + sum(P[p][k][s, idx[k]] for k in range(g.n) if k != p)
                    assert abs(val - u_def(g, p, [S[k][idx[k]] for k in range(g.n)])) < 1e-9
            # PDO's equilibrium: certify must agree with brute force
            r = solve_pdo(g, time_limit=30)
            assert r.status == "NE", (g.name, own, r.status)
            c = certify(g, r.profile)
            br = brute_regret(g, r.profile)
            assert c["ok"] and abs(c["max_regret"] - br) < 1e-7, (g.name, own, c["max_regret"], br)
            mixed += max(r.profile.support_sizes()) > 1
            # a profile that is not an equilibrium: uniform over a few feasible points
            bad = MixedProfile([X[p][:3] for p in range(g.n)], [np.full(len(X[p][:3]), 1 / len(X[p][:3])) for p in range(g.n)])
            cb = certify(g, bad)
            bb = brute_regret(g, bad)
            assert abs(cb["max_regret"] - bb) < 1e-7 and cb["ok"] == (bb <= 1e-6), (g.name, own)
            # an infeasible strategy: ignored when unplayed, rejected when played
            inf = np.ones(g.dim(0))
            if not g.is_feasible(0, inf):
                sup = [list(s) for s in r.profile.support]
                pr = [np.array(w, float) for w in r.profile.probs]
                sup[0] = sup[0] + [inf]
                pr[0] = np.append(pr[0], 0.0)
                assert certify(g, MixedProfile(sup, pr))["ok"]
                pr[0] = np.append(pr[0][:-1] * 0.5, 0.5)
                assert not certify(g, MixedProfile(sup, pr))["ok"]
    assert mixed >= 10, "the test must exercise mixed equilibria"
    print("payoff conventions and certificate match brute force on 80 games,", mixed, "with a mixed equilibrium")


def test_lemke_nb_failure_modes():
    rng = np.random.default_rng(1)
    seen = set()
    for _ in range(300):
        n = int(rng.integers(2, 6)); sizes = [int(v) for v in rng.integers(2, 25, size=n)]
        a = [rng.integers(-50, 50, size=s).astype(float) for s in sizes]
        P = [[rng.integers(-99, 99, size=(sizes[p], sizes[k])).astype(float) if k != p else None for k in range(n)]
             for p in range(n)]
        M, q, off = polymatrix_lcp(a, P, sizes)
        N = off[-1]
        q = q.copy(); q[:N] = 1e-7 * rng.random(N)
        zb = np.zeros(len(q), bool); zb[N:] = True; zb[:N] = rng.random(N) < 0.15     # arbitrary, often singular
        try:
            lemke_nb(M, q, zb, max_pivots=60 * len(q) + 2000); seen.add("ok")
        except RayTermination:
            seen.add("ray")
        except np.linalg.LinAlgError:
            seen.add("singular")
        except RuntimeError:
            seen.add("limit")
        z, piv, _ = lemke_nb(M, q, np.zeros(len(q), bool))                           # cold start always solves
        assert piv > 0
    print("compiled Lemke: only documented outcomes on 300 arbitrary warm bases", sorted(seen))


if __name__ == "__main__":
    test_conventions_and_certificate()
    test_lemke_nb_failure_modes()
