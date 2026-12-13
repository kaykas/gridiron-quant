"""Generalized multi-tier waiver contingency chain builder.

In priority-ordered or inverted-standings waiver leagues, submitting a single
claim leaves low-priority teams vulnerable to being sniped and walking away
empty-handed. Building a ranked contingency chain ensures claims cascade
automatically until one succeeds under the weekly acquisition cap.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence


@dataclass(frozen=True)
class LeagueWaiverRules:
    """Configurable waiver policy parameters for any fantasy league."""

    max_depth: int = 5
    round_number: int = 1
    require_paired_drop_at_cap: bool = True
    roster_cap: int = 18
    current_roster_size: int = 18
    comment_prefix: str = "Contingency priority"


def build_waiver_contingency_chain(
    targets: Sequence[Dict[str, Any]],
    default_drop_id: Optional[str] = None,
    max_depth: int = 5,
    *,
    rules: Optional[LeagueWaiverRules] = None,
) -> List[Dict[str, Any]]:
    """Build an ordered priority list of conditional waiver claims.

    Args:
        targets: Ranked target player dicts with at least ``id`` and ``name``.
        default_drop_id: Optional paired drop player ID (required if roster is at cap
            under ``rules.require_paired_drop_at_cap``).
        max_depth: Maximum number of contingency rungs to emit.
        rules: Optional ``LeagueWaiverRules`` overriding depth, round, and cap behavior.
    """
    cfg = rules or LeagueWaiverRules(max_depth=max_depth)
    depth = cfg.max_depth if rules is not None else max_depth
    if depth < 1:
        raise ValueError(f"max_depth must be >= 1, got {depth!r}")

    at_cap = cfg.current_roster_size >= cfg.roster_cap
    if rules is not None and cfg.require_paired_drop_at_cap and at_cap and not default_drop_id:
        raise ValueError(
            "default_drop_id is required when current_roster_size >= roster_cap"
        )

    drop_str = str(default_drop_id) if default_drop_id else ""
    seen_ids: set[str] = set()
    chain: List[Dict[str, Any]] = []

    for target in targets:
        pid = str(target["id"])
        if pid in seen_ids:
            continue
        seen_ids.add(pid)
        rank = len(chain) + 1
        chain.append({
            "priority": rank,
            "round": cfg.round_number,
            "add_player_id": pid,
            "add_player_name": target.get("name", "Unknown"),
            "add_position": target.get("position", ""),
            "add_team": target.get("team", ""),
            "drop_player_id": drop_str,
            "comment": f"{cfg.comment_prefix} #{rank}",
        })
        if len(chain) >= depth:
            break
    return chain


def build_faab_waiver_plan(
    targets: Sequence[Dict[str, Any]],
    *,
    remaining_budget: float,
    weeks_remaining: int = 7,
    default_drop_id: Optional[str] = None,
    max_depth: int = 5,
) -> List[Dict[str, Any]]:
    """Build a FAAB-calibrated waiver contingency ladder.

    Tiers:
      - ``multi_week_starter`` (delta >= 5.0 pts over displaced starter): 25-35% of remaining FAAB
      - ``flex_upgrade`` (delta >= 2.5 pts): 8-15% of remaining FAAB
      - ``streaming_specialist`` (1-week DEF/K matchup stream): $0-$1 tiebreaker

    Every rung pairs the same fungible drop by default so at most one claim executes
    for that drop slot while preserving remaining budget.
    """
    if max_depth < 1:
        raise ValueError(f"max_depth must be >= 1, got {max_depth!r}")
    weekly_pace = max(0.0, float(remaining_budget)) / max(1, int(weeks_remaining))
    seen_ids: set[str] = set()
    ladder: List[Dict[str, Any]] = []

    for target in targets:
        pid = str(target["id"])
        if pid in seen_ids:
            continue
        seen_ids.add(pid)
        rank = len(ladder) + 1
        delta = float(target.get("delta_vs_starter", 0.0))
        tier = str(
            target.get("tier")
            or (
                "multi_week_starter"
                if delta >= 5.0
                else "flex_upgrade"
                if delta >= 2.5
                else "streaming_specialist"
            )
        )
        if remaining_budget <= 0:
            bid = 0
        elif tier == "multi_week_starter":
            raw_bid = min(remaining_budget * 0.35, max(weekly_pace * 2.2, delta * 2.5))
            bid = max(1, int(round(raw_bid)))
        elif tier == "flex_upgrade":
            raw_bid = min(remaining_budget * 0.15, max(weekly_pace * 0.9, delta * 1.5))
            bid = max(1, int(round(raw_bid)))
        else:
            bid = 1 if remaining_budget >= 5 and delta >= 1.5 else 0

        bid = int(min(bid, int(remaining_budget)))
        pct = round((bid / remaining_budget) * 100.0, 1) if remaining_budget > 0 else 0.0
        drop_id = str(target.get("drop_player_id") or default_drop_id or "")
        ladder.append({
            "priority": rank,
            "add_player_id": pid,
            "add_player_name": str(target.get("name", "Unknown")),
            "add_position": str(target.get("position", "")),
            "add_team": str(target.get("team", "")),
            "drop_player_id": drop_id,
            "tier": tier,
            "delta_vs_starter": round(delta, 2),
            "faab_bid": bid,
            "faab_pct_of_remaining": pct,
        })
        if len(ladder) >= max_depth:
            break
    return ladder
