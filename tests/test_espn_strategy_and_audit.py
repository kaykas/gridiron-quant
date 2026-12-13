"""Offline tests for ESPN v3 live adapter, FAAB planner, season strategy, and snapshot audit."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from ff_engine.adapters.espn_live import extract_espn_slot_rules, parse_espn_league_payload
from ff_engine.cli import main as cli_main
from ff_engine.dashboard import build_espn_dashboard_data, render_dashboard_html
from ff_engine.monte_carlo import POS_CV
from ff_engine.season_strategy import (
    RosterAsset,
    classify_playoff_stream_hold,
    detect_superflex_qb_deficit,
    evaluate_multiweek_lookahead,
    evaluate_trade_proposal,
)
from ff_engine.snapshot_audit import (
    audit_fair_snapshots,
    fit_coverage_volatilities,
    verify_snapshot_integrity,
    write_projection_snapshot,
)
from ff_engine.waiver_contingency import build_faab_waiver_plan


def _sample_espn_payload() -> dict:
    return {
        "id": 999999,
        "seasonId": 2026,
        "scoringPeriodId": 10,
        "settings": {
            "name": "Gridiron Quant Test League",
            "scoringSettings": {"scoringItems": [{"statId": 53, "points": 0.5}]},
            "rosterSettings": {
                "lineupSlotCounts": {"0": 1, "2": 2, "4": 2, "6": 1, "17": 1, "16": 1, "23": 2, "7": 0}
            },
            "acquisitionSettings": {"acquisitionBudget": 100},
        },
        "members": [
            {"id": "M1", "displayName": "Manager One"},
            {"id": "M2", "displayName": "Manager Two"},
        ],
        "schedule": [
            {"matchupPeriodId": 1, "home": {"teamId": 1, "totalPoints": 122.5}, "away": {"teamId": 2, "totalPoints": 108.0}},
            {"matchupPeriodId": 2, "home": {"teamId": 1, "totalPoints": 115.0}, "away": {"teamId": 2, "totalPoints": 130.0}},
        ],
        "teams": [
            {
                "id": 1,
                "name": "Alpha Quant",
                "owners": ["M1"],
                "record": {"overall": {"wins": 1, "losses": 1, "ties": 0, "pointsFor": 237.5, "pointsAgainst": 238.0}},
                "transactionCounter": {"acquisitionBudgetSpent": 28},
                "roster": {
                    "entries": [
                        {
                            "playerId": 101,
                            "lineupSlotId": 0,
                            "playerPoolEntry": {
                                "player": {
                                    "id": 101,
                                    "defaultPositionId": 1,
                                    "proTeamId": 12,
                                    "stats": [{"statSourceId": 1, "scoringPeriodId": 10, "appliedTotal": 21.4}],
                                }
                            },
                        },
                        {
                            "playerId": 102,
                            "lineupSlotId": 2,
                            "playerPoolEntry": {
                                "player": {
                                    "id": 102,
                                    "defaultPositionId": 2,
                                    "proTeamId": 2,
                                    "stats": [{"statSourceId": 1, "scoringPeriodId": 10, "appliedTotal": 16.8}],
                                }
                            },
                        },
                        {
                            "playerId": 103,
                            "lineupSlotId": 20,  # bench should be excluded from starters
                            "playerPoolEntry": {
                                "player": {
                                    "id": 103,
                                    "defaultPositionId": 3,
                                    "proTeamId": 9,
                                    "stats": [{"statSourceId": 1, "scoringPeriodId": 10, "appliedTotal": 11.0}],
                                }
                            },
                        },
                    ]
                },
            },
            {
                "id": 2,
                "name": "Beta Variance",
                "owners": ["M2"],
                "record": {"overall": {"wins": 1, "losses": 1, "ties": 0, "pointsFor": 238.0, "pointsAgainst": 237.5}},
                "transactionCounter": {"acquisitionBudgetSpent": 40},
                "roster": {
                    "entries": [
                        {
                            "playerId": 201,
                            "lineupSlotId": 0,
                            "playerPoolEntry": {
                                "player": {
                                    "id": 201,
                                    "defaultPositionId": 1,
                                    "proTeamId": 33,
                                    "stats": [{"statSourceId": 1, "scoringPeriodId": 10, "appliedTotal": 20.1}],
                                }
                            },
                        },
                        {
                            "playerId": 202,
                            "lineupSlotId": 4,
                            "playerPoolEntry": {
                                "player": {
                                    "id": 202,
                                    "defaultPositionId": 3,
                                    "proTeamId": 21,
                                    "stats": [{"statSourceId": 1, "scoringPeriodId": 10, "appliedTotal": 15.2}],
                                }
                            },
                        },
                    ]
                },
            },
        ],
    }


def test_espn_payload_parsing_and_dashboard_render() -> None:
    payload = _sample_espn_payload()
    rules = extract_espn_slot_rules(payload["settings"])
    assert rules["wildcard"] == 2
    assert rules["wildcardEligible"] == ["RB", "WR", "TE"]

    analysis = parse_espn_league_payload(payload)
    assert analysis.n_teams == 2
    assert analysis.scoring_label == "Half PPR"
    assert analysis.standings[0].faab_remaining in (60.0, 72.0)
    assert len(analysis.sim_rosters["1"]) == 2  # bench excluded

    dash = build_espn_dashboard_data(analysis, seed=7, sims=400)
    html = render_dashboard_html(dash)
    assert dash.source_mode == "espn"
    assert "Gridiron Quant Test League" in html
    assert "Alpha Quant" in html


def test_faab_waiver_plan_tiers_and_budget_cap() -> None:
    targets = [
        {"id": "A1", "name": "Bellcow Backup", "position": "RB", "team": "KC", "delta_vs_starter": 6.2},
        {"id": "A2", "name": "Slot Flex", "position": "WR", "team": "BUF", "delta_vs_starter": 3.1},
        {"id": "A3", "name": "Stream DST", "position": "DEF", "team": "MIN", "delta_vs_starter": 1.8},
    ]
    ladder = build_faab_waiver_plan(targets, remaining_budget=60, weeks_remaining=5, default_drop_id="D9")
    assert len(ladder) == 3
    assert ladder[0]["tier"] == "multi_week_starter"
    assert ladder[1]["tier"] == "flex_upgrade"
    assert ladder[2]["tier"] == "streaming_specialist"
    assert ladder[0]["faab_bid"] > ladder[1]["faab_bid"] >= ladder[2]["faab_bid"] >= 1
    assert all(r["drop_player_id"] == "D9" for r in ladder)
    assert all(r["faab_bid"] <= 60 for r in ladder)

    zero_budget = build_faab_waiver_plan(targets, remaining_budget=0, default_drop_id="D9")
    assert all(r["faab_bid"] == 0 for r in zero_budget)


def test_multiweek_lookahead_superflex_and_playoff_hold() -> None:
    roster = [
        RosterAsset("qb1", "Starter QB", "QB", "KC", 20.0, bye_week=12, mnf_weeks=(10,), nfl_win_pct=0.78),
        RosterAsset("rb1", "RB One", "RB", "BUF", 16.0, bye_week=11, nfl_win_pct=0.70),
        RosterAsset("rb2", "RB Two", "RB", "DET", 14.0, nfl_win_pct=0.75),
        RosterAsset("wr1", "WR One", "WR", "PHI", 15.0, nfl_win_pct=0.72),
        RosterAsset("wr2", "WR Two", "WR", "MIN", 13.0, nfl_win_pct=0.68),
        RosterAsset("te1", "TE One", "TE", "BAL", 11.0, nfl_win_pct=0.65),
        RosterAsset("k1", "Kicker One", "K", "DAL", 9.0, nfl_win_pct=0.50),
        RosterAsset("def1", "Playoff DST", "DEF", "MIN", 9.5, nfl_win_pct=0.68, playoff_opp_itts=(18.5, 19.2, 19.8)),
        RosterAsset("def2", "Rental DST", "DEF", "CAR", 7.0, nfl_win_pct=0.25, playoff_opp_itts=(24.5, 25.0, 23.8)),
    ]
    look = evaluate_multiweek_lookahead(roster, current_week=10)
    assert 11 in look["mnf_gaps"]
    assert 10 not in look["mnf_gaps"]
    assert any(a["week"] == 11 and a["position"] == "RB" for a in look["bye_alerts"])
    assert any(a["week"] == 12 and a["position"] == "QB" for a in look["bye_alerts"])

    sf_def = detect_superflex_qb_deficit(roster, {"QB": 1, "wildcard": 1, "wildcardEligible": None})
    assert sf_def["is_structural_deficit"] is True
    assert sf_def["deficit"] == 1

    std_def = detect_superflex_qb_deficit(roster, {"QB": 1, "wildcard": 1, "wildcardEligible": ["RB", "WR", "TE"]})
    assert std_def["is_structural_deficit"] is False

    hold = classify_playoff_stream_hold(roster[7], postseason_scoring=True)
    rental = classify_playoff_stream_hold(roster[8], postseason_scoring=True)
    assert hold["classification"] == "PLAYOFF_HOLD"
    assert rental["classification"] == "STREAM_RENTAL"


def test_trade_proposal_evaluator() -> None:
    rules = {
        "base": {"QB": 1, "RB": 2, "WR": 2, "TE": 1, "K": 1, "DEF": 1},
        "wildcard": 1,
        "wildcardEligible": ["RB", "WR", "TE"],
        "mondaySlot": False,
    }
    roster = [
        RosterAsset("qb1", "QB1", "QB", "KC", 20.0, nfl_win_pct=0.75),
        RosterAsset("rb1", "RB1", "RB", "DET", 17.0, nfl_win_pct=0.75),
        RosterAsset("rb2", "RB2", "RB", "BUF", 14.0, nfl_win_pct=0.70),
        RosterAsset("wr1", "WR1", "WR", "PHI", 15.0, nfl_win_pct=0.72),
        RosterAsset("wr2", "WR2", "WR", "MIN", 10.0, nfl_win_pct=0.35),
        RosterAsset("wr3", "WR3", "WR", "NYG", 8.0, nfl_win_pct=0.25),
        RosterAsset("te1", "TE1", "TE", "BAL", 10.0, nfl_win_pct=0.68),
        RosterAsset("k1", "K1", "K", "DAL", 9.0, nfl_win_pct=0.50),
        RosterAsset("def1", "DEF1", "DEF", "PIT", 9.0, nfl_win_pct=0.65),
    ]
    upgrade = evaluate_trade_proposal(
        roster,
        give_ids=["wr2"],
        receive_assets=[RosterAsset("wr_elite", "Elite WR", "WR", "BUF", 16.5, nfl_win_pct=0.75)],
        current_week=10,
        rules=rules,
        postseason_scoring=True,
    )
    assert upgrade["verdict"] == "ACCEPT"
    assert upgrade["starter_points_delta"] > 5.0
    assert upgrade["playoff_equity_delta"] > 0.0

    injured = evaluate_trade_proposal(
        roster,
        give_ids=["wr2"],
        receive_assets=[RosterAsset("wr_out", "Injured WR", "WR", "BUF", 16.5, is_active_starter=False)],
        current_week=10,
        rules=rules,
    )
    assert injured["verdict"] == "DECLINE"


def test_pre_kickoff_snapshot_audit_volatility_fit_and_cli(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    kickoff = "2026-10-09T00:15:00+00:00"
    pre_snap_b = write_projection_snapshot(
        tmp_path / "w5_base.json",
        season=2026,
        week=5,
        source="baseline",
        first_kickoff_utc=kickoff,
        captured_at_utc="2026-10-08T12:00:00+00:00",
        records=[{"player_id": f"P{i}", "position": "QB", "points": 22.0} for i in range(10)],
    )
    pre_snap_c = write_projection_snapshot(
        tmp_path / "w5_cand.json",
        season=2026,
        week=5,
        source="candidate",
        first_kickoff_utc=kickoff,
        captured_at_utc="2026-10-08T12:00:00+00:00",
        records=[{"player_id": f"P{i}", "position": "QB", "points": 17.5} for i in range(10)],
    )
    post_snap = write_projection_snapshot(
        tmp_path / "w6_late.json",
        season=2026,
        week=6,
        source="candidate",
        first_kickoff_utc=kickoff,
        captured_at_utc="2026-10-09T01:00:00+00:00",
        records=[{"player_id": "P0", "position": "QB", "points": 17.0}],
    )

    assert verify_snapshot_integrity(pre_snap_b)[0] is True
    assert verify_snapshot_integrity(post_snap)[0] is False

    tampered = dict(pre_snap_b, records=[{"player_id": "P0", "position": "QB", "points": 99.0}])
    assert verify_snapshot_integrity(tampered)[0] is False

    bundles = []
    for wk in (5, 6, 7, 8):
        bundles.append({
            "week": wk,
            "actuals": {f"P{i}": 17.0 for i in range(10)},
            "snapshots": {"baseline": pre_snap_b, "candidate": pre_snap_c},
        })
    bundles.append({
        "week": 9,
        "actuals": {"P0": 17.0},
        "snapshots": {"baseline": pre_snap_b, "candidate": post_snap},
    })

    audit = audit_fair_snapshots(bundles)
    assert audit["fair_week_count"] == 4
    assert audit["candidate_week_wins"] == 4
    assert audit["adoption_rule_met"] is True
    assert audit["aggregate_candidate_mae"] < audit["aggregate_baseline_mae"]

    obs = [
        {"position": "QB", "projected": 20.0, "actual": 20.0 + d}
        for d in (-12.0, -8.0, -4.0, 0.0, 2.0, 5.0, 9.0, 14.0)
    ]
    vol_fit = fit_coverage_volatilities(obs)
    assert vol_fit["QB"]["n"] == 8
    assert vol_fit["QB"]["achieved_coverage"] >= 0.6827

    bundle_path = tmp_path / "audit_input.json"
    bundle_path.write_text(json.dumps({"weekly_bundles": bundles, "observations": obs}), encoding="utf-8")
    rc = cli_main(["audit", "--input", str(bundle_path), "--format", "json"])
    assert rc == 0
    parsed = json.loads(capsys.readouterr().out)
    assert parsed["snapshot_audit"]["adoption_rule_met"] is True
    assert "QB" in parsed["volatility_fit"]


def test_calibrated_12_week_pos_cv_defaults() -> None:
    assert POS_CV == {
        "QB": 0.57,
        "RB": 0.58,
        "WR": 0.66,
        "TE": 0.70,
        "K": 0.56,
        "DEF": 0.92,
    }
