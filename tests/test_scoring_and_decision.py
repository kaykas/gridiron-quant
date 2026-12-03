"""Tests for scoring, decision_scoring, missingness contracts, and component flattening."""
from __future__ import annotations

import unittest

from ff_engine import decision_scoring, scoring
from ff_engine.decision_scoring import KickerDistanceScenario


class TestScoringAndDecisionScoring(unittest.TestCase):
    def test_linear_offense_and_te_premium(self):
        stat = {"rec": 5.0, "recYd": 60.0, "recTD": 1.0}
        wr = scoring.score_player("WR", stat)
        te = scoring.score_player("TE", stat)
        self.assertEqual(wr.total, round(0.3 * 5 + 0.1 * 60 + 6.0, 2))
        self.assertEqual(te.total, round(1.0 * 5 + 0.1 * 60 + 6.0, 2))
        # Custom override
        te_2ppr = scoring.score_te(stat, {"teRec": 2.0})
        self.assertEqual(te_2ppr.total, round(2.0 * 5 + 0.1 * 60 + 6.0, 2))

    def test_kicker_floor_scenario_and_breakeven(self):
        rec = {
            "playerId": "k1",
            "identity": {"name": "Synth K1", "scoredPosition": "K", "team": "ALP"},
            "components": {"kicking": {"fg": 2.0, "xp": 2.4}},
            "missingFields": [],
            "warnings": [],
        }
        floor_p = decision_scoring.score_record(rec, k_scenario=None)
        self.assertEqual(floor_p.points, 8.4)
        self.assertEqual(floor_p.score_status, "partial")

        scen_p = decision_scoring.score_record(
            rec, k_scenario=KickerDistanceScenario(default_mean_distance=40.0)
        )
        self.assertEqual(scen_p.points, 12.4)
        self.assertEqual(scen_p.score_status, "scenario")

        be = decision_scoring.kicker_break_even([floor_p], 10.84, fg_counts={"k1": 2.0})
        self.assertAlmostEqual(be[0]["breakEvenDistance"], 24.4, places=1)

    def test_def_nonlinear_tiers_and_unscorable_missing_bands(self):
        rec = {
            "playerId": "d1",
            "identity": {"name": "Synth DEF", "scoredPosition": "DEF", "team": "ALP"},
            "components": {"defense": {"pts_allowed": 20.0, "tya": 250.0, "sk": 2.0, "int": 1.0, "fr": 0.0}},
            "missingFields": [],
            "warnings": [],
        }
        p20 = decision_scoring.score_record(rec)
        rec["components"]["defense"]["pts_allowed"] = 21.0
        p21 = decision_scoring.score_record(rec)
        self.assertEqual(p20.points - p21.points, 2.0)

        bad_def = {
            "playerId": "d2",
            "identity": {"name": "Synth DEF2", "scoredPosition": "DEF", "team": "BRV"},
            "components": {"defense": {"sk": 3.0}},
            "missingFields": [],
            "warnings": [],
        }
        p_bad = decision_scoring.score_record(bad_def)
        self.assertIsNone(p_bad.points)
        self.assertEqual(p_bad.score_status, "unscorable")

    def test_flatten_components_later_non_null_overrides_earlier_none(self):
        rec = {
            "playerId": "w1",
            "identity": {"name": "Synth WR", "scoredPosition": "WR", "team": "ALP"},
            "components": {
                "rushing": {"rec_yds": None, "rush_yds": 10.0},
                "receiving": {"rec": 5.0, "rec_yds": 75.0, "rec_td": 1.0},
            },
            "missingFields": [],
            "warnings": [],
        }
        p = decision_scoring.score_record(rec)
        self.assertEqual(p.points, 16.0)
        self.assertNotIn("rec_yds", p.missing_fields)

    def test_null_offense_field_not_double_reported(self):
        rec = {
            "playerId": "q1",
            "identity": {"name": "Synth QB", "scoredPosition": "QB", "team": "ALP"},
            "components": {"passing": {"pass_yds": 250.0, "pass_td": 2.0, "pass_int": None}},
            "missingFields": [],
            "warnings": [],
        }
        p = decision_scoring.score_record(rec)
        self.assertIn("pass_int", p.missing_fields)
        self.assertFalse(any(m.startswith("int (structurally absent") for m in p.missing_fields))


if __name__ == "__main__":
    unittest.main()
