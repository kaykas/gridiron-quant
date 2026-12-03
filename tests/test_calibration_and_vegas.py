"""Tests for CalibrationPipeline, walk-forward evaluation, and VegasOddsAdapter."""
from __future__ import annotations

import random
import unittest

from ff_engine.calibration import (
    PRESET_EMPIRICAL_BLEND_75_25,
    PRESET_MFL_QB_SHIFTED,
    PRESET_RAW_MFL,
    PRESET_SLEEPER_ONLY,
    CalibrationInput,
    CalibrationPipeline,
    fit_empirical_profile,
    walk_forward_evaluate,
)
from ff_engine.vegas_adapter import VegasGameLine, VegasOddsAdapter


class TestCalibrationAndVegas(unittest.TestCase):
    def test_vegas_missing_line_is_neutral_and_aliases_match(self):
        va = VegasOddsAdapter()
        for pos in ("QB", "RB", "WR", "TE", "K", "DEF"):
            self.assertEqual(va.get_game_script_multiplier(3, "KC", pos), 1.0)

        va.register_game(VegasGameLine(week=3, away_team="WSH", home_team="KC", over_under=44.0, spread=-6.0))
        self.assertEqual(va.game_count, 1)
        self.assertEqual(va.get_implied_team_total(3, "KC"), va.get_implied_team_total(3, "KCC"))
        self.assertEqual(va.get_spread(3, "WSH"), va.get_spread(3, "WAS"))
        for pos in ("QB", "RB", "WR", "TE", "DEF"):
            self.assertEqual(
                va.get_game_script_multiplier(3, "KC", pos),
                va.get_game_script_multiplier(3, "KCC", pos),
            )

    def test_calibration_presets_shrinkage_and_missingness(self):
        qb_bk = CalibrationInput("q2", "QB", mfl_projection=3.0, sleeper_projection=None)
        self.assertEqual(CalibrationPipeline(PRESET_MFL_QB_SHIFTED).predict(qb_bk).calibrated_points, 2.0)

        qb_st = CalibrationInput("q1", "QB", mfl_projection=22.0, sleeper_projection=18.0)
        self.assertEqual(CalibrationPipeline(PRESET_EMPIRICAL_BLEND_75_25).predict(qb_st).calibrated_points, 17.75)
        self.assertEqual(CalibrationPipeline(PRESET_SLEEPER_ONLY).predict(qb_st).calibrated_points, 18.0)

        # Offensive Vegas and momentum default to 0.0
        wr = CalibrationInput("w1", "WR", mfl_projection=12.0, sleeper_projection=12.0, raw_vegas_delta=2.0, raw_momentum_delta=1.5)
        out_wr = CalibrationPipeline(PRESET_SLEEPER_ONLY).predict(wr)
        self.assertEqual(out_wr.calibrated_points, 12.0)
        self.assertEqual(out_wr.shadow_components["raw_vegas_delta"], 2.0)

        # DEF Opp ITT only when has_vegas_line=True
        d_yes = CalibrationInput("d1", "DEF", mfl_projection=7.5, has_vegas_line=True, opp_itt=14.0)
        d_no = CalibrationInput("d1", "DEF", mfl_projection=7.5, has_vegas_line=False, opp_itt=14.0)
        self.assertEqual(CalibrationPipeline(PRESET_SLEEPER_ONLY).predict(d_yes).calibrated_points, 10.3)
        self.assertEqual(CalibrationPipeline(PRESET_SLEEPER_ONLY).predict(d_no).calibrated_points, 7.5)

        # Both missing -> None
        miss = CalibrationInput("m1", "RB", mfl_projection=None, sleeper_projection=None)
        self.assertIsNone(CalibrationPipeline(PRESET_SLEEPER_ONLY).predict(miss).calibrated_points)

    def test_walk_forward_zero_lookahead_leakage(self):
        def build(poison_w5: bool):
            rng = random.Random(101)
            by_w = {}
            for w in range(1, 7):
                rows = []
                for i in range(12):
                    true_mu = 16.0 + rng.gauss(0, 2.5)
                    act = true_mu + rng.gauss(0, 3.5) + (400.0 if poison_w5 and w == 5 else 0.0)
                    rows.append(CalibrationInput(
                        f"q_{w}_{i}", "QB",
                        mfl_projection=true_mu + 5.0 + rng.gauss(0, 1.5),
                        sleeper_projection=true_mu + rng.gauss(0, 1.0),
                        actual_points=act, week=w,
                    ))
                by_w[w] = rows
            return by_w

        clean = walk_forward_evaluate(build(False), fit_empirical_profile, min_train_weeks=2)
        poison = walk_forward_evaluate(build(True), fit_empirical_profile, min_train_weeks=2)
        raw = walk_forward_evaluate(build(False), PRESET_RAW_MFL, min_train_weeks=2)

        w5_c = next(x for x in clean["weeks"] if x["week"] == 5)
        w5_p = next(x for x in poison["weeks"] if x["week"] == 5)
        self.assertEqual(w5_c["fitted_qb_shift"], w5_p["fitted_qb_shift"])
        self.assertLess(clean["mae"], raw["mae"])


if __name__ == "__main__":
    unittest.main()
