"""Differential property tests for slot-mask DP (solve_fast) vs exhaustive oracle (solve)."""
from __future__ import annotations

import random
import time
import unittest

from ff_engine.lineup_decision import (
    DEFAULT_SLOT_RULES,
    DecisionPlayer,
    alternatives_to_current,
    enumerate_legal_assignments,
    enumerate_unique_assignments,
    monday_opportunity_report,
    solve,
    solve_fast,
    validate_rules,
)


def _mk(pid: str, pos: str, pts: float | None, *, monday: bool = False) -> DecisionPlayer:
    return DecisionPlayer(
        player_id=pid,
        name=f"Synth-{pid}",
        position=pos,
        team="ALP",
        points=pts,
        score_status=("unscorable" if pts is None else "complete"),
        score_basis="synthetic",
        monday_eligible=monday,
        ineligible_reason=("unscorable" if pts is None else None),
    )


class TestSolverDPDifferential(unittest.TestCase):
    def test_validate_rules_rejects_booleans_and_empty_wildcard_eligible(self):
        self.assertTrue(validate_rules({"base": {"QB": True}}))
        self.assertTrue(validate_rules({"base": {"QB": 1}, "wildcard": False}))
        self.assertTrue(validate_rules({"base": {"QB": 1}, "wildcard": 1, "wildcardEligible": []}))
        self.assertTrue(validate_rules({"base": {"QB": 1}, "mondaySlot": "false"}))
        self.assertTrue(validate_rules({}))
        self.assertEqual(validate_rules(DEFAULT_SLOT_RULES), [])

    def test_exact_fsum_beats_two_decimal_rounding(self):
        rules = {"base": {"QB": 1, "RB": 1}, "wildcard": 0, "mondaySlot": False}
        players = [_mk("q1", "QB", 10.0), _mk("a_hi", "RB", 10.004), _mk("z_lo", "RB", 10.001)]
        self.assertEqual(solve(players, rules)["optimal"].slots["RB"].player_id, "a_hi")
        self.assertEqual(solve_fast(players, rules)["optimal"].slots["RB"].player_id, "a_hi")

    def test_negative_monday_player_is_skipped(self):
        rules = {"base": {"QB": 1, "DEF": 1}, "wildcard": 0, "mondaySlot": True}
        players = [_mk("q1", "QB", 20.0), _mk("d1", "DEF", 8.0), _mk("d_neg", "DEF", -3.0, monday=True)]
        res = solve_fast(players, rules)
        self.assertTrue(res["ok"])
        self.assertFalse(res["mondayFilled"])
        self.assertEqual(res["totalPoints"], 28.0)

    def test_differential_240_randomized_rosters(self):
        rng = random.Random(2026)
        rule_variants = [
            {"base": {"QB": 1, "RB": 2, "WR": 2, "TE": 1, "DEF": 1}, "wildcard": 1, "mondaySlot": True},
            {"base": {"QB": 1, "RB": 2, "WR": 2, "TE": 1}, "wildcard": 2, "wildcardEligible": ["RB", "WR", "TE"], "mondaySlot": False},
            {"base": {"QB": 1, "RB": 1, "WR": 2, "DEF": 1}, "wildcard": 2, "mondaySlot": True},
            {"base": {"QB": 1, "RB": 1, "WR": 1, "TE": 1, "DEF": 1}, "wildcard": 0, "mondaySlot": True},
        ]
        checked = 0
        for v_idx, rules in enumerate(rule_variants):
            positions = list(rules["base"].keys())
            for trial in range(60):
                players = []
                idx = 0
                for pos in positions:
                    for _ in range(rng.randint(1, 3)):
                        idx += 1
                        if rng.random() < 0.08:
                            pts = None
                        elif trial % 3 == 0:
                            pts = float(rng.choice([-2, 0, 5, 8, 8, 10, 12]))
                        else:
                            pts = round(rng.uniform(-4.0 if pos == "DEF" else 1.0, 22.0), 3)
                        players.append(_mk(f"p{idx:03d}", pos, pts, monday=(rng.random() < 0.25)))
                rng.shuffle(players)

                ro = solve(players, rules)
                rd = solve_fast(players, rules)
                checked += 1
                self.assertEqual(rd["ok"], ro["ok"])
                if ro["ok"]:
                    self.assertAlmostEqual(rd["exactTotal"], ro["exactTotal"], places=9)
                    self.assertEqual(rd["totalPoints"], ro["totalPoints"])
                    self.assertEqual(rd["mondayFilled"], ro["mondayFilled"])
                    self.assertEqual(set(rd["optimal"].player_ids), set(ro["optimal"].player_ids))
                    if trial < 10:
                        uniq = enumerate_unique_assignments(players, rules, prune=True)
                        best_u = max(uniq, key=lambda a: (a.exact_total, tuple(sorted(a.player_ids, reverse=True))))
                        self.assertAlmostEqual(best_u.exact_total, ro["exactTotal"], places=9)
        self.assertEqual(checked, 240)

    def test_locked_slots_and_monday_report_and_alternatives(self):
        rules = {"base": {"QB": 1, "RB": 2, "WR": 2, "TE": 1}, "wildcard": 1, "mondaySlot": True}
        players = [
            _mk("q1", "QB", 22.0), _mk("q2", "QB", 12.0),
            _mk("r1", "RB", 18.0), _mk("r2", "RB", 14.0), _mk("r3", "RB", 11.0, monday=True),
            _mk("w1", "WR", 17.0), _mk("w2", "WR", 13.0), _mk("w3", "WR", 9.0),
            _mk("t1", "TE", 12.0), _mk("t2", "TE", 8.0),
        ]
        locked = solve_fast(players, rules, locked_slots={"QB": "q2"})
        self.assertEqual(locked["optimal"].slots["QB"].player_id, "q2")
        self.assertEqual(locked["optimal"].slots["Wildcard"].player_id, "q1")

        mnf = monday_opportunity_report(players, rules)
        self.assertEqual(mnf["mondayPlayer"]["playerId"], "r3")
        self.assertGreater(mnf["foregoneValue"]["netGainVsNoMondayOptimum"], 0.0)

        alt = alternatives_to_current(
            players,
            {"QB": "q2", "RB1": "r1", "RB2": "r2", "WR1": "w1", "WR2": "w2", "TE": "t1", "Wildcard": "w3", "Monday": "r3"},
            rules,
        )
        self.assertTrue(alt["legality"]["legal"])
        self.assertGreater(alt["optimalComparison"]["deltaOptimalMinusCurrent"], 0.0)

    def test_scaling_on_60_player_pool(self):
        rng = random.Random(7)
        positions = ["QB", "RB", "WR", "TE", "K", "DEF"]
        players = [
            _mk(f"p{i:03d}", positions[i % 6], round(rng.uniform(2.0, 24.0), 2), monday=(i % 7 == 0))
            for i in range(60)
        ]
        rules = {"base": {"QB": 1, "RB": 2, "WR": 2, "TE": 1, "K": 1, "DEF": 1}, "wildcard": 2, "mondaySlot": True}
        t0 = time.perf_counter()
        res = solve_fast(players, rules)
        self.assertTrue(res["ok"])
        self.assertLess(time.perf_counter() - t0, 0.5)


if __name__ == "__main__":
    unittest.main()
