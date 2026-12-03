"""Scenario scoring of normalized forecast components under league rules.

Converts a week's projection component means into fantasy points using
``ff_engine.scoring`` while enforcing an explicit missingness contract
(missing is unknown, never zero):

  1. Linear offense (QB/RB/WR/TE): exact arithmetic over provider mean
     components; absent or null fields are tracked explicitly as missing.
  2. Kicker distance scenarios: separates the known floor (FG made + XP)
     from any user-selected mean made-FG distance parameter d.
  3. Defense band-at-mean: applies nonlinear PA/YA tiers to projected means
     and labels the output as a scenario rather than an expected band value.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional

from . import scoring
from .lineup_decision import DecisionPlayer

_OFFENSE_MAP = {
    "pass_td": "passTD", "pass_yds": "passYd", "pass_int": "int",
    "rush_td": "rushTD", "rush_yds": "rushYd", "rush_att": "rushAtt",
    "rec_td": "recTD", "rec_yds": "recYd", "rec": "rec",
}
_DEF_MAP = {
    "pts_allowed": "pointsAllowed", "tya": "yardsAllowed",
    "sk": "sack", "int": "interception", "fr": "fumbleRecovery",
}


def _k_floor_basis(fg_coef: float, xp_coef: float, fg_known: bool, xp_known: bool) -> str:
    parts = []
    if fg_known:
        parts.append(f"{fg_coef}*FGmade")
    if xp_known:
        parts.append(f"{xp_coef}*XP")
    present = " + ".join(parts) if parts else "(no present components)"
    unknown = []
    if not fg_known:
        unknown.append("FGmade (unknown, not zero)")
    if not xp_known:
        unknown.append("XP (unknown, not zero)")
    unknown.append("distance bonus UNKNOWN (no scenario selected)")
    return f"k-floor: {present} exactly; {'; '.join(unknown)}"


def _k_scenario_basis(
    fg_coef: float,
    xp_coef: float,
    dist_coef: float,
    d: float,
    fg_known: bool,
    xp_known: bool,
) -> str:
    parts = []
    if fg_known:
        parts.append(f"{fg_coef}*FGmade")
    if xp_known:
        parts.append(f"{xp_coef}*XP")
    if fg_known and dist_coef:
        parts.append(f"{dist_coef}*FGmade*d")
    present = " + ".join(parts) if parts else "(no present components)"
    unknown = []
    if not fg_known:
        unknown.append("FGmade (unknown, not zero)")
    if not xp_known:
        unknown.append("XP (unknown, not zero)")
    suffix = f"; {'; '.join(unknown)}" if unknown else ""
    return (
        f"k-scenario: {present} with user-selected mean made-FG distance "
        f"d={d}yd{suffix}"
    )


DEF_SCORE_BASIS = (
    "def-band-at-mean SCENARIO: nonlinear PA/YA tiers applied to provider MEAN "
    "projection; not the expected band score over the outcome distribution"
)
EXACT_LINEAR_BASIS = (
    "exact linear league-formula arithmetic over provider mean components; "
    "linearity makes score-of-means exact for these events, but this is a "
    "point estimate, not a probability"
)


@dataclass
class KickerDistanceScenario:
    """Explicit, user-selected kicker distance assumption."""

    default_mean_distance: Optional[float] = None
    per_player: dict[str, float] = field(default_factory=dict)

    def distance_for(self, player_id: str) -> Optional[float]:
        return self.per_player.get(player_id, self.default_mean_distance)


def _flatten_components(record: dict[str, Any]) -> dict[str, Optional[float]]:
    """Merge grouped components into one flat map while letting a later non-null
    value override an earlier None."""
    flat: dict[str, Optional[float]] = {}
    for _, vals in (record.get("components") or {}).items():
        if not isinstance(vals, dict):
            continue
        for key, val in vals.items():
            if key == "_conflicts":
                continue
            if key not in flat:
                flat[key] = val
            elif flat[key] is None and val is not None:
                flat[key] = val
            elif flat[key] is not None and val is not None and flat[key] != val:
                continue
    return flat


def score_record(
    record: dict[str, Any],
    *,
    rules: Optional[dict[str, Any]] = None,
    k_scenario: Optional[KickerDistanceScenario] = None,
    monday_eligible: bool = False,
    provenance: Optional[dict[str, Any]] = None,
) -> DecisionPlayer:
    """Score one normalized forecast record into a ``DecisionPlayer``."""
    raw_pid = record.get("playerId")
    pid = "" if raw_pid is None else str(raw_pid)
    identity = record.get("identity") or {}
    position = identity.get("scoredPosition")
    name = identity.get("name") or pid
    team = identity.get("team")
    missing = list(record.get("missingFields") or [])
    warnings = list(record.get("warnings") or [])
    flat = _flatten_components(record)

    base_kwargs = dict(
        player_id=pid,
        name=name,
        position=position or "?",
        team=team,
        monday_eligible=monday_eligible,
        warnings=warnings,
        provenance=provenance or {},
    )

    def _with_missing(extra_missing: list[str]) -> dict[str, Any]:
        kw = dict(base_kwargs)
        kw["missing_fields"] = extra_missing
        return kw

    if position not in scoring.SCORERS:
        return DecisionPlayer(
            points=None,
            score_status="unscorable",
            score_basis="no scored position resolved from identity",
            ineligible_reason="position unresolved or not a league-scored position",
            **_with_missing(missing),
        )

    if position in ("QB", "RB", "WR", "TE"):
        stat: dict[str, Any] = {}
        present_missing: list[str] = []
        present_missing_events: set[str] = set()
        any_present = False
        for src_key, event in _OFFENSE_MAP.items():
            if src_key not in flat:
                continue
            val = flat.get(src_key)
            if val is None:
                present_missing.append(src_key)
                present_missing_events.add(event)
            else:
                stat[event] = val
                any_present = True

        fums = [flat.get(k) for k in ("fum_lost", "rush_fum_lost", "rec_fum_lost")]
        fum_vals = [f for f in fums if f is not None]
        if fum_vals:
            stat["fumbleLost"] = max(fum_vals)
            if (flat.get("rush_fum_lost") or 0) and (flat.get("rec_fum_lost") or 0):
                warnings = warnings + [
                    "fumbles-lost appear in both rushing and receiving displays "
                    "with non-zero values; counted once (max) to avoid double-counting"
                ]
        else:
            fum_keys_present = [
                k for k in ("fum_lost", "rush_fum_lost", "rec_fum_lost") if k in flat
            ]
            if fum_keys_present:
                present_missing.append("fumbleLost (fumble fields null)")
                present_missing_events.add("fumbleLost")

        if not any_present and not fum_vals:
            return DecisionPlayer(
                points=None,
                score_status="unscorable",
                score_basis=EXACT_LINEAR_BASIS,
                ineligible_reason="no component fields present in forecast record",
                **_with_missing(missing),
            )

        coef = scoring.get_offense_coef(position, rules)
        uncovered = [
            k for k in coef if k not in stat and k not in present_missing_events
        ]
        if uncovered:
            present_missing.extend(
                f"{k} (structurally absent from forecast)" for k in sorted(uncovered)
            )
        bd = scoring.score_player(position, stat, rules)
        all_missing = missing + present_missing
        status = "complete" if not all_missing else "partial"
        basis = EXACT_LINEAR_BASIS
        if present_missing:
            basis += (
                f"; PARTIAL - component fields absent from feed: "
                f"{sorted(present_missing)}; their contribution is unknown, not zero"
            )
        kw = _with_missing(all_missing)
        kw["warnings"] = warnings
        return DecisionPlayer(
            points=bd.total,
            score_status=status,
            score_basis=basis,
            **kw,
        )

    if position == "K":
        fg_val = flat.get("fg")
        xp_val = flat.get("xp")
        if fg_val is None and xp_val is None:
            return DecisionPlayer(
                points=None,
                score_status="unscorable",
                score_basis="kicker scoring needs projected FG-made count and/or XP count",
                ineligible_reason="no kicking components present in forecast record",
                **_with_missing(missing),
            )
        k_coef = scoring.get_k_coef(rules)
        fg_coef = k_coef.get("fgMade", 3.0)
        xp_coef = k_coef.get("xp", 1.0)
        dist_coef = k_coef.get("fgLengthPerYd", 0.05)
        k_missing: list[str] = []
        partial_sum = 0.0
        if fg_val is not None:
            partial_sum += fg_coef * float(fg_val)
        else:
            k_missing.append("fg (unknown, not zero)")
        if xp_val is not None:
            partial_sum += xp_coef * float(xp_val)
        else:
            k_missing.append("xp (unknown, not zero)")
        floor = round(partial_sum, 2)
        fg_known = fg_val is not None
        xp_known = xp_val is not None
        d = k_scenario.distance_for(pid) if k_scenario else None
        all_missing = missing + k_missing
        if d is None:
            return DecisionPlayer(
                points=floor,
                score_status="partial",
                score_basis=_k_floor_basis(fg_coef, xp_coef, fg_known, xp_known),
                **_with_missing(
                    all_missing + ["fgDistance (no per-kick distance in provider feed)"]
                ),
            )
        dist_bonus = 0.0
        if fg_val is not None and dist_coef != 0:
            dist_bonus = dist_coef * float(fg_val) * float(d)
        scenario_pts = round(floor + dist_bonus, 2)
        return DecisionPlayer(
            points=scenario_pts,
            score_status="scenario",
            score_basis=_k_scenario_basis(fg_coef, xp_coef, dist_coef, d, fg_known, xp_known),
            **_with_missing(
                all_missing + ["fgDistance (scenario-supplied, not provider data)"]
            ),
        )

    # DEF
    stat_def: dict[str, Any] = {}
    missing_def: list[str] = []
    for src_key, event in _DEF_MAP.items():
        val = flat.get(src_key)
        if val is None:
            missing_def.append(src_key)
        else:
            stat_def[event] = val
    if "pointsAllowed" not in stat_def or "yardsAllowed" not in stat_def:
        return DecisionPlayer(
            points=None,
            score_status="unscorable",
            score_basis=DEF_SCORE_BASIS,
            ineligible_reason=(
                "missing projected pointsAllowed/yardsAllowed means "
                f"({sorted(missing_def)}); band scenario cannot be applied"
            ),
            **_with_missing(missing + missing_def),
        )
    def_event_coef = scoring.get_def_event_coef(rules)
    mapped_events = set(_DEF_MAP.values())
    uncovered_def = [
        k for k in def_event_coef if k not in stat_def and k not in mapped_events
    ]
    if uncovered_def:
        missing_def.extend(
            f"{k} (structurally absent from forecast)" for k in sorted(uncovered_def)
        )
    bd = scoring.score_def(stat_def, rules)
    all_missing = missing + missing_def
    status = "complete" if not all_missing else "partial"
    basis = DEF_SCORE_BASIS
    if missing_def:
        basis += (
            f"; PARTIAL - event means absent from feed: {sorted(missing_def)}; "
            "their contribution is unknown, not zero"
        )
    return DecisionPlayer(
        points=bd.total,
        score_status=status,
        score_basis=basis,
        **_with_missing(all_missing),
    )


def kicker_break_even(
    kickers: list[DecisionPlayer],
    alternative_points: float,
    *,
    fg_counts: dict[str, float],
    rules: Optional[dict[str, Any]] = None,
    base_starter_ids: Optional[set[str]] = None,
) -> list[dict[str, Any]]:
    """Compute conditional pairwise break-even FG distance d* against an alternative."""
    k_coef = scoring.get_k_coef(rules)
    dist_coef = k_coef.get("fgLengthPerYd", 0.05)
    out: list[dict[str, Any]] = []
    for k in kickers:
        fg = fg_counts.get(k.player_id, 0.0)
        is_floor = k.score_basis is not None and "k-floor" in k.score_basis
        floor = k.points if is_floor else None
        entry: dict[str, Any] = {"playerId": k.player_id, "name": k.name}
        if base_starter_ids and k.player_id in base_starter_ids:
            entry["inBaseSlot"] = True
            entry["note"] = "already occupies a base K slot; break-even vs wildcard does not apply"
            entry["floor"] = floor
            out.append(entry)
            continue
        if floor is None:
            entry["note"] = "scenario already applied; break-even computed from floor elsewhere"
            out.append(entry)
            continue
        entry["floor"] = floor
        if fg <= 0:
            entry["breakEvenDistance"] = None
            entry["note"] = "zero projected FG makes; distance bonus cannot apply"
            out.append(entry)
            continue
        if dist_coef == 0:
            entry["breakEvenDistance"] = None
            entry["note"] = "distance bonus coefficient is zero in profile"
            out.append(entry)
            continue
        d_star = (alternative_points - floor) / (dist_coef * fg)
        entry["alternativePoints"] = alternative_points
        entry["breakEvenDistance"] = round(d_star, 1)
        entry["distanceCoefficient"] = dist_coef
        entry["interpretation"] = (
            f"ties the alternative if mean made-FG distance is {round(d_star, 1)}yd"
            if d_star > 0
            else "already leads at the floor before any distance bonus"
        )
        entry["caveat"] = (
            "conditional pairwise comparison against one fixed alternative; "
            "exact scenario sweep is authoritative for lineup composition"
        )
        out.append(entry)
    return out
