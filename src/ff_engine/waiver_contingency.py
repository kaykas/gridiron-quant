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
