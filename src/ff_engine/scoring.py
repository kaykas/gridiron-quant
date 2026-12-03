"""Configurable weekly fantasy football scoring engine.

Scores box-score-shaped weekly stat lines across all six standard positions:
  - QB / RB / WR / TE: linear combinations of passing, rushing, receiving,
    and turnover events (supports custom PPR, TE-premium, and 4pt/6pt pass TD).
  - K: per-kick field goal distance scoring (base + per-yard bonus) plus XP.
    Never invents distances when per-kick lengths are absent.
  - DEF: nonlinear points-allowed and yards-allowed tier tables plus flat
    per-event stats (sacks, interceptions, fumble recoveries, blocks, safeties,
    defensive touchdowns).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional

# Default league scoring profile (customizable via optional ``rules`` override).
QB_COEF = {
    "passTD": 6.0, "passYd": 0.03, "int": -2.0,
    "rushTD": 6.0, "rushYd": 0.05, "rushAtt": 0.03,
    "recTD": 6.0, "recYd": 0.05, "rec": 0.03,
    "twoPt": 2.0, "fumbleLost": -2.0,
}
RB_WR_COEF = {
    "passTD": 6.0, "passYd": 0.03, "int": -2.0,
    "rushTD": 6.0, "rushYd": 0.1, "rushAtt": 0.1,
    "recTD": 6.0, "recYd": 0.1, "rec": 0.3,
    "twoPt": 2.0, "fumbleLost": -2.0, "returnTD": 6.0,
}
TE_COEF = {**RB_WR_COEF, "rec": 1.0}
K_COEF = {"fgMade": 3.0, "fgLengthPerYd": 0.05, "xp": 1.0}

# Nonlinear DEF tier tables: (min_inclusive, max_inclusive, points).
DEF_POINTS_ALLOWED_TIERS = [
    (0, 6, 8.0), (7, 13, 6.0), (14, 20, 4.0),
    (21, 27, 2.0), (28, 34, -3.0), (35, 9999, -5.0),
]
DEF_YARDS_ALLOWED_TIERS = [
    (0, 99, 8.0), (100, 199, 4.0), (200, 399, 2.0), (400, 9999, -3.0),
]
DEF_EVENT_COEF = {
    "sack": 1.0, "interception": 2.0, "fumbleRecovery": 2.0,
    "blockedKick": 2.0, "safety": 2.0, "defTD": 4.0,
}


def _tier_points(value: int, tiers: list[tuple[int, int, float]]) -> float:
    for lo, hi, pts in tiers:
        if lo <= value <= hi:
            return pts
    return 0.0


def _overrides(rules: Optional[dict[str, Any]]) -> dict[str, Any]:
    return rules or {}


def _offense_coef(position: str, rules: Optional[dict[str, Any]]) -> dict[str, float]:
    ov = _overrides(rules)
    if position == "QB":
        base = dict(ov.get("qb") or QB_COEF)
    elif position == "TE":
        base = dict(ov.get("rbWr") or RB_WR_COEF)
        base["rec"] = float(ov.get("teRec", 1.0))
    else:
        base = dict(ov.get("rbWr") or RB_WR_COEF)
    return {k: float(v) for k, v in base.items()}


def _k_coef(rules: Optional[dict[str, Any]]) -> dict[str, float]:
    ov = _overrides(rules)
    return {k: float(v) for k, v in (ov.get("k") or K_COEF).items()}


def _def_tiers(key: str, default, rules: Optional[dict[str, Any]]):
    ov = _overrides(rules)
    raw = ov.get(key)
    if not raw:
        return default
    return [(int(lo), int(hi), float(pts)) for lo, hi, pts in raw]


def _def_events(rules: Optional[dict[str, Any]]) -> dict[str, float]:
    ov = _overrides(rules)
    return {k: float(v) for k, v in (ov.get("defEvents") or DEF_EVENT_COEF).items()}


@dataclass
class ScoreBreakdown:
    total: float
    components: dict[str, float] = field(default_factory=dict)


def score_qb(stat: dict[str, Any], rules: Optional[dict[str, Any]] = None) -> ScoreBreakdown:
    return _score_offense(stat, _offense_coef("QB", rules))


def score_rb_wr(stat: dict[str, Any], rules: Optional[dict[str, Any]] = None) -> ScoreBreakdown:
    return _score_offense(stat, _offense_coef("RB", rules))


def score_te(stat: dict[str, Any], rules: Optional[dict[str, Any]] = None) -> ScoreBreakdown:
    return _score_offense(stat, _offense_coef("TE", rules))


def _score_offense(stat: dict[str, Any], coef: dict[str, float]) -> ScoreBreakdown:
    components: dict[str, float] = {}
    total = 0.0
    for key, weight in coef.items():
        count = stat.get(key, 0) or 0
        pts = weight * count
        if pts:
            components[key] = round(pts, 4)
        total += pts
    return ScoreBreakdown(total=round(total, 2), components=components)


def score_k(stat: dict[str, Any], rules: Optional[dict[str, Any]] = None) -> ScoreBreakdown:
    """Score kicker stats using per-kick distances when present; flag when absent."""
    k_coef = _k_coef(rules)
    components: dict[str, float] = {}
    fg_distances = stat.get("fgDistances", [])
    fg_count = len(fg_distances) if fg_distances else stat.get("fgMade", 0) or 0
    if fg_distances:
        fg_base = k_coef["fgMade"] * fg_count
        fg_len_bonus = sum(k_coef["fgLengthPerYd"] * d for d in fg_distances)
    else:
        fg_base = k_coef["fgMade"] * fg_count
        fg_len_bonus = 0.0
        components["_warning_no_fg_distances"] = 0.0
    xp = stat.get("xp", 0) or 0
    xp_pts = k_coef["xp"] * xp
    components["fgMade"] = round(fg_base, 4)
    components["fgLengthBonus"] = round(fg_len_bonus, 4)
    components["xp"] = round(xp_pts, 4)
    total = fg_base + fg_len_bonus + xp_pts
    return ScoreBreakdown(total=round(total, 2), components=components)


def score_def(stat: dict[str, Any], rules: Optional[dict[str, Any]] = None) -> ScoreBreakdown:
    """Score team defense using nonlinear PA/YA tiers plus defensive events."""
    components: dict[str, float] = {}
    total = 0.0
    if "pointsAllowed" not in stat or "yardsAllowed" not in stat:
        raise ValueError(
            "DEF scoring requires weekly/scenario pointsAllowed and yardsAllowed"
        )
    pa_pts = _tier_points(
        int(stat["pointsAllowed"]),
        _def_tiers("defPointsAllowedTiers", DEF_POINTS_ALLOWED_TIERS, rules),
    )
    ya_pts = _tier_points(
        int(stat["yardsAllowed"]),
        _def_tiers("defYardsAllowedTiers", DEF_YARDS_ALLOWED_TIERS, rules),
    )
    components["pointsAllowedTier"] = pa_pts
    components["yardsAllowedTier"] = ya_pts
    total += pa_pts + ya_pts
    for key, weight in _def_events(rules).items():
        count = stat.get(key, 0) or 0
        pts = weight * count
        if pts:
            components[key] = round(pts, 4)
        total += pts
    return ScoreBreakdown(total=round(total, 2), components=components)


SCORERS = {
    "QB": score_qb,
    "RB": score_rb_wr,
    "WR": score_rb_wr,
    "TE": score_te,
    "K": score_k,
    "DEF": score_def,
}


def score_player(
    position: str,
    stat: dict[str, Any],
    rules: Optional[dict[str, Any]] = None,
) -> ScoreBreakdown:
    pos = position.upper()
    if pos not in SCORERS:
        raise ValueError(f"unsupported position for scoring: {position}")
    return SCORERS[pos](stat, rules)


def get_k_coef(rules: Optional[dict[str, Any]] = None) -> dict[str, float]:
    return _k_coef(rules)


def get_offense_coef(position: str, rules: Optional[dict[str, Any]] = None) -> dict[str, float]:
    return _offense_coef(position, rules)


def get_def_event_coef(rules: Optional[dict[str, Any]] = None) -> dict[str, float]:
    return _def_events(rules)
