"""Tests for Factor-Copula Shifted-Lognormal / Shifted-Gamma Monte Carlo and scoring rules."""
from __future__ import annotations

import math
import random
import unittest

from ff_engine.monte_carlo import POS_FLOOR, SimPlayer, SimulationConfig, simulate_league_week
from ff_engine.scoring_rules import (
    binary_log_loss,
    brier_score,
    crps_from_samples,
    interval_coverage,
    mc_se,
    pit_value,
    ranked_probability_score,
)


def _pearson(xs: list[float], ys: list[float]) -> float:
    n = len(xs)
    mx = math.fsum(xs) / n
    my = math.fsum(ys) / n
    cov = math.fsum((x - mx) * (y - my) for x, y in zip(xs, ys))
    vx = math.fsum((x - mx) ** 2 for x in xs)
    vy = math.fsum((y - my) ** 2 for y in ys)
    return cov / math.sqrt(vx * vy)


class TestMonteCarloAndScoringRules(unittest.TestCase):
    def test_exact_mean_preservation_across_fractions_and_distributions(self):
        for dist in ("shifted_lognormal", "shifted_gamma"):
            for frac in (1.0, 0.5, 0.1):
                players = [
                    SimPlayer("te1", "TE", "ALP", "BRV", "g1", current_points=3.0,
                              rem_mean=10.0 * frac, full_base_mean=10.0, rem_fraction=frac),
                    SimPlayer("def1", "DEF", "BRV", "ALP", "g1", current_points=1.0,
                              rem_mean=8.0 * frac, full_base_mean=8.0, rem_fraction=frac),
                    SimPlayer("qb1", "QB", "ALP", "BRV", "g1", current_points=6.0,
                              rem_mean=20.0 * frac, full_base_mean=20.0, rem_fraction=frac),
                ]
                res = simulate_league_week(
                    {"T1": players},
                    SimulationConfig(
                        n_sims=10000,
                        seed=f"oss-{dist}-{frac}",
                        correlated=False,
                        distribution=dist,
                        store_player_samples=True,
                    ),
                )
                assert res.player_samples is not None
                for p in players:
                    draws = res.player_samples[p.player_id]
                    emp_mean = math.fsum(draws) / len(draws)
                    self.assertAlmostEqual(emp_mean, p.current_points + p.rem_mean, delta=0.18)

    def test_negative_outcomes_and_correlations(self):
        qb = SimPlayer("qb1", "QB", "ALP", "BRV", "g1", rem_mean=20.0, full_base_mean=20.0)
        wr = SimPlayer("wr1", "WR", "ALP", "BRV", "g1", rem_mean=14.0, full_base_mean=14.0)
        opp_def = SimPlayer("d1", "DEF", "BRV", "ALP", "g1", rem_mean=5.0, full_base_mean=5.0)
        res = simulate_league_week(
            {"T1": [qb, wr], "T2": [opp_def]},
            SimulationConfig(
                n_sims=8000,
                seed=99,
                correlated=True,
                include_independent_baseline=True,
                store_player_samples=True,
            ),
        )
        assert res.player_samples is not None
        assert res.independent_baseline is not None
        r_stack = _pearson(list(res.player_samples["qb1"]), list(res.player_samples["wr1"]))
        r_opp = _pearson(list(res.player_samples["qb1"]), list(res.player_samples["d1"]))
        self.assertGreater(r_stack, 0.22)
        self.assertLess(r_opp, -0.22)
        self.assertTrue(any(x < 0.0 for x in res.player_samples["d1"]))
        self.assertGreaterEqual(min(res.player_samples["d1"]), POS_FLOOR["DEF"] - 1.0)
        self.assertGreater(res.teams["T1"].simulated_std, res.independent_baseline.teams["T1"].simulated_std)

    def test_determinism_rng_isolation_and_fair_tie_splitting(self):
        rosters = {
            "A": [SimPlayer("pa", "QB", "ALP", "BRV", "g1", current_points=100.0, rem_fraction=0.0)],
            "B": [SimPlayer("pb", "QB", "BRV", "ALP", "g1", current_points=100.0, rem_fraction=0.0)],
            "C": [SimPlayer("pc", "QB", "CRV", "DRK", "g2", current_points=90.0, rem_fraction=0.0)],
        }
        state_before = random.getstate()
        r1 = simulate_league_week(rosters, SimulationConfig(n_sims=300, seed=42))
        r2 = simulate_league_week(dict(reversed(list(rosters.items()))), SimulationConfig(n_sims=300, seed=42))
        self.assertEqual(state_before, random.getstate())
        self.assertEqual(r1, r2)
        self.assertAlmostEqual(r1.teams["A"].rank_probs[1], 0.5, places=6)
        self.assertAlmostEqual(r1.teams["B"].rank_probs[1], 0.5, places=6)
        self.assertEqual(r1.teams["C"].rank_probs[3], 1.0)

    def test_proper_scoring_rules(self):
        samples = [10.0, 14.0, 18.0, 22.0, 26.0]
        actual = 19.0
        m = len(samples)
        ref_crps = sum(abs(x - actual) for x in samples) / m - sum(abs(x - y) for x in samples for y in samples) / (2 * m * m)
        self.assertAlmostEqual(crps_from_samples(samples, actual), ref_crps, places=12)
        self.assertAlmostEqual(brier_score([0.8, 0.2], [1, 0]), 0.04, places=12)
        self.assertLess(binary_log_loss([0.9, 0.1], [1, 0]), binary_log_loss([0.5, 0.5], [1, 0]))
        self.assertAlmostEqual(ranked_probability_score([0.0, 1.0, 0.0], 2), 0.0, places=12)
        self.assertAlmostEqual(pit_value([1.0, 2.0, 2.0, 3.0], 2.0), 0.5, places=12)
        self.assertAlmostEqual(mc_se(0.5, 10000), 0.005, places=9)
        cov = interval_coverage([[0, 5, 10], [0, 5, 10]], [5.0, 15.0], alpha=0.80)
        self.assertAlmostEqual(cov["empirical_coverage"], 0.5, places=12)


if __name__ == "__main__":
    unittest.main()
