"""Tests for waiver contingency builder, protocol adapters, synthetic data, and CLI."""
from __future__ import annotations

import contextlib
import io
import json
import unittest

from ff_engine.adapters import (
    EspnProviderStub,
    MflProviderStub,
    SleeperProviderStub,
    SyntheticLeagueProvider,
)
from ff_engine.cli import main as cli_main
from ff_engine.interfaces import ProjectionProvider
from ff_engine.waiver_contingency import LeagueWaiverRules, build_waiver_contingency_chain


class TestWaiverAdaptersAndCLI(unittest.TestCase):
    def test_waiver_contingency_chain_and_cap_guard(self):
        targets = [
            {"id": "101", "name": "Target A", "position": "RB", "team": "ALP"},
            {"id": "102", "name": "Target B", "position": "WR", "team": "BRV"},
            {"id": "101", "name": "Target A dup", "position": "RB", "team": "ALP"},
        ]
        rules = LeagueWaiverRules(max_depth=5, roster_cap=18, current_roster_size=18)
        with self.assertRaises(ValueError):
            build_waiver_contingency_chain(targets, default_drop_id=None, rules=rules)

        chain = build_waiver_contingency_chain(targets, default_drop_id="999", rules=rules)
        self.assertEqual(len(chain), 2)
        self.assertEqual(chain[0]["priority"], 1)
        self.assertEqual(chain[1]["add_player_id"], "102")
        self.assertEqual(chain[0]["drop_player_id"], "999")

    def test_provider_protocol_conformance(self):
        synth = SyntheticLeagueProvider(seed=7, n_franchises=6)
        self.assertIsInstance(synth, ProjectionProvider)
        snap = synth.fetch_snapshot(season=2026, week=3)
        self.assertEqual(len(snap.rosters), 6)
        self.assertEqual(snap.metadata.week, 3)

        for stub in (MflProviderStub(), EspnProviderStub(), SleeperProviderStub()):
            self.assertIsInstance(stub, ProjectionProvider)
            with self.assertRaises(NotImplementedError):
                stub.fetch_snapshot(season=2026, week=1)

    def test_cli_demo_solve_simulate_backtest_json_offline(self):
        for argv in (
            ["demo", "--seed", "42", "--sims", "400", "--format", "json"],
            ["solve", "--seed", "42", "--format", "json"],
            ["simulate", "--seed", "42", "--sims", "400", "--teams", "6", "--format", "json"],
            ["backtest", "--weeks", "5", "--seed", "42", "--sims", "200", "--format", "json"],
        ):
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = cli_main(argv)
            self.assertEqual(rc, 0, f"CLI failed for {argv}")
            parsed = json.loads(buf.getvalue())
            self.assertIsInstance(parsed, dict)


if __name__ == "__main__":
    unittest.main()
