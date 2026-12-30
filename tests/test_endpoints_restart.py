"""Independent regression examples, distinct from the benchmark set."""
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code"))
from ipgsolve.game import Game, MixedProfile
from ipgsolve.lemke import polymatrix_lcp, lemke_from_basis
from ipgsolve.lemke_nb import lemke_nb
from ipgsolve.dd_game import solve_dd_sd
from ipgsolve.verify import certify


def test_restart():
    # One strategy each, then a new row for player 0 with own payoff 3.
    # Subtracting block minima and scaling by 4 changes both basic costs.
    def game(a):
        b = np.zeros((len(a), 1))
        return polymatrix_lcp([np.array(a), np.zeros(1)],
                              [[None, b], [b.T, None]], [len(a), 1])[:2]

    old, q0 = game([0])
    np.testing.assert_allclose(np.linalg.solve(-old, q0), [1, 1, 2, 2])
    M, q = game([0, 3])
    zbasic = np.array([True, False, True, True, True])
    H = np.where(zbasic, -M, np.eye(5))
    # Entries are lambda_00, w_01, lambda_10, v_0, v_1.
    np.testing.assert_allclose(np.linalg.solve(H, q), [1, -.75, 1, 1.25, .5])
    for run in (lemke_from_basis, lemke_nb):
        z, pivots, labels = run(M, q, zbasic)
        np.testing.assert_allclose(z, [0, 1, 1, .5, .5], atol=1e-10)
        assert pivots > 0 and labels[1] and not labels[0]

    # With two rows per player and all variables basic, the second row
    # of player 0 ties but gets zero mass. Removing it leaves a singular basis.
    # Both players have identical payoffs for their first action. Their second
    # action earns the probability of the opponent's second action minus a cost.
    pair = np.diag([0., 1.])
    M, q, _ = polymatrix_lcp([np.array([0., -.5]), np.zeros(2)],
                              [[None, pair], [pair, None]], [2, 2])
    z = np.linalg.solve(-M, q)
    np.testing.assert_allclose(z[:4], [1, 0, .5, .5], atol=1e-12)
    keep = [0, 2, 3, 4, 5]
    assert np.linalg.matrix_rank(M[np.ix_(keep, keep)]) < 5


def test_negative_welfare():
    # Two binary variables per player, exactly one selected. Both receive
    # the same matrix payoff. The two pure equilibria pay -1 and -3 each.
    # Indifference gives p(first)=1/4 for both, payoff -13/4 each.
    A = np.array([[1., 1.], [-1., -1.]])
    Q = np.array([[-1., -4.], [-4., -3.]])
    Z = np.zeros((2, 2))
    game = Game([np.zeros(2)]*2, [[Z, Q], [Q, Z]], [A]*2, [np.array([1., -1.])]*2,
                [np.zeros(2)]*2, [np.ones(2)]*2, [np.ones(2, bool)]*2)
    seed = MixedProfile([list(np.eye(2))]*2, [np.array([.25, .75])]*2)
    assert certify(game, seed)["ok"]
    for objective, welfare in [("SW", -2.), ("minSW", -6.5)]:
        for presolve in [-1, 0]:
            r = solve_dd_sd(game, objective=objective, start=seed, reduce=True,
                            pi_bounds=True, presolve=presolve, time_limit=15)
            assert r.stats["solver_status"] == 2 and certify(game, r.profile)["ok"]
            assert abs(r.stats["bound"]-welfare) < 1e-6
            assert abs(sum(game.expected_payoff(i, r.profile) for i in range(2))-welfare) < 1e-6


if __name__ == "__main__":
    test_restart()
    test_negative_welfare()
    print("Restart and signed welfare tests passed.")
