"""Unit tests for the self-contained HTML league dashboard and Sleeper parser."""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from ff_engine.adapters.sleeper_live import parse_sleeper_league_payload
from ff_engine.cli import main as cli_main
from ff_engine.dashboard import (
    build_demo_dashboard_data,
    build_sleeper_dashboard_data,
    render_dashboard_html,
)


class TestDashboardAndSleeper(unittest.TestCase):
    def test_demo_dashboard_html_is_offline_and_deterministic(self) -> None:
        data_a = build_demo_dashboard_data(seed=42, sims=500, backtest_weeks=4)
        data_b = build_demo_dashboard_data(seed=42, sims=500, backtest_weeks=4)
        html_a = render_dashboard_html(data_a)
        html_b = render_dashboard_html(data_b)

        self.assertEqual(data_a.n_teams, 12)
        self.assertEqual(len(data_a.teams), 12)
        self.assertEqual(len(data_a.calibration_rows), 4)
        self.assertEqual(len(data_a.simulator_rows), 2)
        self.assertIn("<!DOCTYPE html>", html_a)
        self.assertIn("League Finish Probabilities", html_a)
        self.assertIn("Exact Slot-Mask DP Optimal Lineup", html_a)
        self.assertIn("Walk-Forward Calibration", html_a)
        self.assertIn("<svg viewBox=", html_a)
        # Zero external CDN stylesheets, scripts, or fonts
        self.assertNotIn("https://cdn.", html_a)
        self.assertNotIn("fonts.googleapis.com", html_a)
        # Deterministic across runs (ignoring tiny solve_ms timing differences)
        self.assertEqual(data_a.teams, data_b.teams)
        self.assertEqual(len(html_a) > 8000, True)

    def test_sleeper_payload_parser_and_dashboard_rendering(self) -> None:
        league_meta = {
            "league_id": "987654321",
            "name": "Quantitative Sunday League <2026>",
            "season": "2026",
            "scoring_settings": {"rec": 0.5},
            "roster_positions": ["QB", "RB", "RB", "WR", "WR", "TE", "FLEX", "K", "DEF", "BN"],
        }
        users = [
            {"user_id": "u1", "display_name": "AlphaMgr", "metadata": {"team_name": "Alpha Quant"}},
            {"user_id": "u2", "display_name": "BetaMgr", "metadata": {"team_name": "Beta Stacks"}},
            {"user_id": "u3", "display_name": "GammaMgr", "metadata": {"team_name": "Gamma Drift"}},
            {"user_id": "u4", "display_name": "DeltaMgr", "metadata": {"team_name": "Delta Hedgers"}},
        ]
        rosters = [
            {"roster_id": 1, "owner_id": "u1", "settings": {"wins": 2, "losses": 0, "ties": 0, "fpts": 260, "fpts_decimal": 50, "fpts_against": 210, "fpts_against_decimal": 0}, "starters": ["p1", "p2"]},
            {"roster_id": 2, "owner_id": "u2", "settings": {"wins": 1, "losses": 1, "ties": 0, "fpts": 255, "fpts_decimal": 0, "fpts_against": 230, "fpts_against_decimal": 0}, "starters": ["p3", "p4"]},
            {"roster_id": 3, "owner_id": "u3", "settings": {"wins": 1, "losses": 1, "ties": 0, "fpts": 215, "fpts_decimal": 25, "fpts_against": 235, "fpts_against_decimal": 0}, "starters": ["p5", "p6"]},
            {"roster_id": 4, "owner_id": "u4", "settings": {"wins": 0, "losses": 2, "ties": 0, "fpts": 240, "fpts_decimal": 0, "fpts_against": 265, "fpts_against_decimal": 75}, "starters": ["p7", "p8"]},
        ]
        weekly_matchups = {
            1: [
                {"roster_id": 1, "matchup_id": 1, "points": 130.5},
                {"roster_id": 4, "matchup_id": 1, "points": 125.0},
                {"roster_id": 2, "matchup_id": 2, "points": 120.0},
                {"roster_id": 3, "matchup_id": 2, "points": 100.25},
            ],
            2: [
                {"roster_id": 1, "matchup_id": 1, "points": 130.0},
                {"roster_id": 2, "matchup_id": 1, "points": 135.0},
                {"roster_id": 3, "matchup_id": 2, "points": 115.0},
                {"roster_id": 4, "matchup_id": 2, "points": 115.0},
            ],
        }

        analysis = parse_sleeper_league_payload(
            league_meta=league_meta,
            users=users,
            rosters=rosters,
            weekly_matchups=weekly_matchups,
            focus_week=3,
        )
        self.assertEqual(analysis.scoring_label, "Half PPR")
        self.assertEqual(analysis.n_teams, 4)
        by_name = {s.team_name: s for s in analysis.standings}
        # Delta scored 240 pts (second-most in W1, tied W2) but went 0-2 -> negative luck delta
        self.assertLess(by_name["Delta Hedgers"].luck_delta, 0.0)
        self.assertGreater(by_name["Alpha Quant"].expected_wins, 1.0)

        dash_data = build_sleeper_dashboard_data(analysis, seed=42, sims=400)
        doc = render_dashboard_html(dash_data)
        # Escapes angle brackets safely
        self.assertIn("Quantitative Sunday League &lt;2026&gt;", doc)
        self.assertIn("All-Play W", doc)
        self.assertIn("Alpha Quant", doc)
        self.assertIn("Delta Hedgers", doc)

    def test_cli_dashboard_subcommand_writes_html(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out_file = Path(tmp) / "league-report.html"
            rc = cli_main([
                "dashboard",
                "--out", str(out_file),
                "--seed", "42",
                "--sims", "400",
                "--weeks", "4",
                "--format", "json",
            ])
            self.assertEqual(rc, 0)
            self.assertTrue(out_file.exists())
            content = out_file.read_text(encoding="utf-8")
            self.assertIn("Gridiron Quant", content)
            self.assertIn("<svg viewBox=", content)


if __name__ == "__main__":
    unittest.main()
