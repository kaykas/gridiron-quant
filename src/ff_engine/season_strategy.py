"""Multi-week season strategy: rolling lookahead, Superflex deficit, playoff equity, and trade valuation.

Extends single-week lineup optimization with season-long roster structure rules
validated across live regular-season and postseason-scoring leagues:
  1. 2-week rolling Monday Night & 4-week bye-horizon structural lookahead.
  2. Superflex / multi-QB Wildcard deficit detection.
  3. Playoff-window DEF/K hold vs. 1-week rental classification (plus NFL
     postseason contention weighting for cumulative Weeks 19-22 formats).
  4. Four-factor trade proposal evaluator combining exact slot-mask DP starter
     delta, replacement/bye depth cost, remaining MNF coverage, and playoff equity.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from .lineup_decision import DEFAULT_SLOT_RULES, DecisionPlayer, solve_fast


@dataclass(frozen=True)
class RosterAsset:
    """Season-context metadata for a rostered or trade-target player."""

    player_id: str
    name: str
    position: str
    team: str
    weekly_points: float
    is_active_starter: bool = True
    bye_week: Optional[int] = None
    mnf_weeks: Tuple[int, ...] = ()
    nfl_win_pct: Optional[float] = None
    playoff_opp_itts: Tuple[float, ...] = ()


def evaluate_multiweek_lookahead(
    roster: Sequence[RosterAsset],
    *,
    current_week: int,
    rules: Optional[Mapping[str, Any]] = None,
    bye_horizon: int = 4,
) -> Dict[str, Any]:
    """Scan Week W and Week W+1 Monday Night coverage plus upcoming bye-week holes.

    In leagues with an optional Monday Night 10th-starter slot, solving Week W+1's
    Monday Night gap one week early prevents bidding wars and avoids empty-slot
    forfeits. This check counts active (non-bye) Monday-eligible players after
    checking whether the base positional roster can absorb upcoming byes.
    """
    slot_rules = dict(rules or DEFAULT_SLOT_RULES)
    monday_on = bool(slot_rules.get("mondaySlot", False))
    active = [p for p in roster if p.is_active_starter]

    mnf_coverage: Dict[int, List[str]] = {}
    mnf_gaps: List[int] = []
    if monday_on:
        for w in (current_week, current_week + 1):
            holders = [
                p.name
                for p in active
                if w in p.mnf_weeks and p.bye_week != w
            ]
            mnf_coverage[w] = holders
            if not holders:
                mnf_gaps.append(w)

    bye_alerts: List[Dict[str, Any]] = []
    raw_base = slot_rules.get("base")
    base_cfg: Mapping[str, Any] = raw_base if isinstance(raw_base, Mapping) else slot_rules
    base_reqs = {
        pos: int(base_cfg.get(pos, 0))
        for pos in ("QB", "RB", "WR", "TE", "K", "DEF")
        if int(base_cfg.get(pos, 0)) > 0
    }
    for w in range(current_week, current_week + max(1, bye_horizon)):
        for pos, req in base_reqs.items():
            avail = [p for p in active if p.position == pos and p.bye_week != w]
            if len(avail) < req:
                bye_alerts.append({
                    "week": w,
                    "position": pos,
                    "required": req,
                    "available": len(avail),
                    "shortfall": req - len(avail),
                })

    priority_actions: List[str] = []
    if current_week in mnf_gaps:
        priority_actions.append(f"URGENT: Acquire an active Week {current_week} Monday Night starter.")
    if (current_week + 1) in mnf_gaps:
        priority_actions.append(
            f"LOOKAHEAD: Pre-stage a Week {current_week + 1} Monday Night player this waiver cycle."
        )
    for alert in bye_alerts:
        priority_actions.append(
            f"BYE GAP (Week {alert['week']}): {alert['position']} has {alert['available']}/{alert['required']} active."
        )

    return {
        "current_week": current_week,
        "monday_slot_enabled": monday_on,
        "mnf_coverage": mnf_coverage,
        "mnf_gaps": mnf_gaps,
        "bye_alerts": bye_alerts,
        "priority_actions": priority_actions,
    }


def detect_superflex_qb_deficit(
    roster: Sequence[RosterAsset],
    rules: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    """Flag a structural QB2 deficit whenever QBs are eligible for Wildcard/Superflex slots."""
    slot_rules = dict(rules or DEFAULT_SLOT_RULES)
    wc_count = int(slot_rules.get("wildcard", 0))
    wc_elig = slot_rules.get("wildcardEligible")
    qb_in_flex = wc_count > 0 and (wc_elig is None or "QB" in {str(p).upper() for p in wc_elig})
    raw_base = slot_rules.get("base")
    base_cfg: Mapping[str, Any] = raw_base if isinstance(raw_base, Mapping) else slot_rules
    base_qb = int(base_cfg.get("QB", 1))
    target_active_qbs = base_qb + (1 if qb_in_flex else 0)

    active_qbs = [p for p in roster if p.position.upper() == "QB" and p.is_active_starter]
    deficit = max(0, target_active_qbs - len(active_qbs))

    return {
        "qb_flex_eligible": qb_in_flex,
        "active_starting_qbs": len(active_qbs),
        "target_active_qbs": target_active_qbs,
        "deficit": deficit,
        "is_structural_deficit": deficit > 0,
        "active_qb_names": [p.name for p in active_qbs],
    }


def classify_playoff_stream_hold(
    asset: RosterAsset,
    *,
    postseason_scoring: bool = False,
    soft_opp_itt_threshold: float = 20.5,
) -> Dict[str, Any]:
    """Distinguish a multi-week playoff-window DEF/K hold from a 1-week stream rental.

    Evaluates average opponent implied team totals across the fantasy playoff
    slate (Weeks 15-17) and, when ``postseason_scoring=True`` (cumulative
    scoring through the Super Bowl / Weeks 19-22), NFL playoff contention via
    current-season win percentage.
    """
    itts = list(asset.playoff_opp_itts)
    avg_opp_itt = round(sum(itts) / len(itts), 2) if itts else None
    soft_playoff_slate = avg_opp_itt is not None and avg_opp_itt <= soft_opp_itt_threshold
    contender = asset.nfl_win_pct is not None and asset.nfl_win_pct >= 0.55

    if postseason_scoring and contender:
        classification = "PLAYOFF_HOLD"
        reason = f"NFL playoff contender (win%={asset.nfl_win_pct:.3f}) carries Weeks 19-22 scoring equity."
    elif soft_playoff_slate:
        classification = "PLAYOFF_HOLD"
        reason = f"Favorable fantasy playoff slate (avg opp ITT {avg_opp_itt:.1f} <= {soft_opp_itt_threshold:.1f})."
    elif postseason_scoring and asset.nfl_win_pct is not None and asset.nfl_win_pct < 0.40:
        classification = "STREAM_RENTAL"
        reason = f"Sub-.400 NFL team (win%={asset.nfl_win_pct:.3f}) carries near-zero Weeks 19-22 equity."
    else:
        classification = "STREAM_RENTAL"
        reason = "No standout playoff matchup edge; fungible 1-week streamer."

    return {
        "player_id": asset.player_id,
        "name": asset.name,
        "position": asset.position,
        "classification": classification,
        "avg_playoff_opp_itt": avg_opp_itt,
        "nfl_win_pct": asset.nfl_win_pct,
        "reason": reason,
    }


def _to_decision_players(assets: Sequence[RosterAsset], week: int) -> List[DecisionPlayer]:
    return [
        DecisionPlayer(
            player_id=a.player_id,
            name=a.name,
            position=a.position,
            team=a.team,
            points=a.weekly_points if a.is_active_starter else 0.0,
            score_status="complete",
            score_basis="season_strategy",
            monday_eligible=(week in a.mnf_weeks and a.bye_week != week),
        )
        for a in assets
    ]


def _playoff_equity_score(assets: Sequence[RosterAsset], postseason_scoring: bool) -> float:
    if not postseason_scoring:
        return 0.0
    total = 0.0
    for a in assets:
        if not a.is_active_starter:
            continue
        wp = 0.50 if a.nfl_win_pct is None else max(0.0, min(1.0, a.nfl_win_pct))
        # Smooth playoff-qualification proxy: sub-.40 teams contribute minimal postseason equity
        mult = 0.0 if wp < 0.40 else (wp - 0.35) / 0.65
        total += a.weekly_points * mult
    return round(total, 2)


def evaluate_trade_proposal(
    current_roster: Sequence[RosterAsset],
    give_ids: Iterable[str],
    receive_assets: Sequence[RosterAsset],
    *,
    current_week: int,
    rules: Optional[Mapping[str, Any]] = None,
    postseason_scoring: bool = False,
) -> Dict[str, Any]:
    """Evaluate a trade across 4 factors: starter DP delta, depth/bye cost, MNF impact, playoff equity."""
    slot_rules = dict(rules or DEFAULT_SLOT_RULES)
    give_set = {str(pid) for pid in give_ids}
    given = [p for p in current_roster if p.player_id in give_set]
    kept = [p for p in current_roster if p.player_id not in give_set]
    new_roster = kept + list(receive_assets)

    # 1. Exact slot-mask DP starter total delta
    before_solve = solve_fast(_to_decision_players(current_roster, current_week), slot_rules)
    after_solve = solve_fast(_to_decision_players(new_roster, current_week), slot_rules)
    before_pts = float(before_solve.get("totalPoints") or 0.0) if before_solve.get("ok") else 0.0
    after_pts = float(after_solve.get("totalPoints") or 0.0) if after_solve.get("ok") else 0.0
    starter_delta = round(after_pts - before_pts, 2)

    # 2. Bye-week depth & Superflex QB impact
    look_before = evaluate_multiweek_lookahead(current_roster, current_week=current_week, rules=slot_rules)
    look_after = evaluate_multiweek_lookahead(new_roster, current_week=current_week, rules=slot_rules)
    bye_gap_delta = len(look_after["bye_alerts"]) - len(look_before["bye_alerts"])
    mnf_gap_delta = len(look_after["mnf_gaps"]) - len(look_before["mnf_gaps"])

    sf_before = detect_superflex_qb_deficit(current_roster, slot_rules)
    sf_after = detect_superflex_qb_deficit(new_roster, slot_rules)
    qb_deficit_delta = sf_after["deficit"] - sf_before["deficit"]

    # 3. Postseason equity delta (Weeks 19-22 formats)
    po_before = _playoff_equity_score(current_roster, postseason_scoring)
    po_after = _playoff_equity_score(new_roster, postseason_scoring)
    playoff_equity_delta = round(po_after - po_before, 2)

    # 4. Composite decision score
    inactive_received = [p.name for p in receive_assets if not p.is_active_starter]
    composite = starter_delta - (bye_gap_delta * 2.5) - (mnf_gap_delta * 4.0) - (qb_deficit_delta * 4.5)
    if postseason_scoring:
        composite += playoff_equity_delta * 0.35
    composite = round(composite, 2)

    if not after_solve.get("ok") or inactive_received:
        verdict = "DECLINE"
    elif composite >= 2.0:
        verdict = "ACCEPT"
    elif composite >= -1.5:
        verdict = "COUNTER"
    else:
        verdict = "DECLINE"

    return {
        "verdict": verdict,
        "composite_score": composite,
        "giving": [p.name for p in given],
        "receiving": [p.name for p in receive_assets],
        "starter_points_before": round(before_pts, 2),
        "starter_points_after": round(after_pts, 2),
        "starter_points_delta": starter_delta,
        "bye_gap_delta": bye_gap_delta,
        "mnf_gap_delta": mnf_gap_delta,
        "superflex_qb_deficit_delta": qb_deficit_delta,
        "playoff_equity_delta": playoff_equity_delta,
        "inactive_received": inactive_received,
        "legal_after_trade": bool(after_solve.get("ok")),
    }
