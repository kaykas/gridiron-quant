"""Exact combinatorial and slot-mask dynamic programming lineup optimizer.

Supports configurable league slot rules:
  - Required base positional slots (e.g. 1 QB, 2 RB, 2 WR, 1 TE, 1 K, 1 DEF)
  - Arbitrary wildcard / flex slots, either unrestricted or position-filtered
    via ``wildcardEligible`` (e.g. ["RB", "WR", "TE"] for standard Dual-Flex)
  - Optional temporal slot constraints (e.g. an optional dedicated Monday-night
    slot requiring a distinct active player from the Monday slate)
  - Already-locked starters (``locked_slots``) for mid-week / in-game re-solves

Provides two provably exact solvers with different performance contracts:
  1. ``solve_fast(players, rules, locked_slots=...)``: O(n * s * 2^s) slot-mask
     dynamic program with lossless dominance pruning. Scales effortlessly to
     large rosters and free-agent pools without materializing assignment trees.
  2. ``solve(players, rules)`` + ``enumerate_legal_assignments(...)``: exhaustive
     enumeration oracle for small rosters and differential verification.
"""
from __future__ import annotations

import itertools
import math
from dataclasses import dataclass, field
from typing import Any, Optional

# Standard configurable default slot rules (1 QB, 2 RB, 2 WR, 1 TE, 1 K, 1 DEF,
# 1 Flex/Wildcard, optional Monday slot). Override per league profile.
DEFAULT_SLOT_RULES: dict[str, Any] = {
    "base": {"QB": 1, "RB": 2, "WR": 2, "TE": 1, "K": 1, "DEF": 1},
    "wildcard": 1,
    "mondaySlot": True,
}


@dataclass
class DecisionPlayer:
    player_id: str
    name: str
    position: str
    team: Optional[str]
    points: Optional[float]
    score_status: str
    score_basis: str
    missing_fields: list[str] = field(default_factory=list)
    ineligible_reason: Optional[str] = None
    monday_eligible: bool = False
    provenance: dict[str, Any] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)

    @property
    def eligible(self) -> bool:
        return (
            self.points is not None
            and math.isfinite(self.points)
            and self.score_status != "unscorable"
            and self.ineligible_reason is None
        )


@dataclass
class Assignment:
    """One legal distinct-player assignment: slot label -> player."""

    slots: dict[str, DecisionPlayer]

    @property
    def player_ids(self) -> list[str]:
        return [p.player_id for p in self.slots.values()]

    @property
    def exact_total(self) -> float:
        return math.fsum(p.points for p in self.slots.values() if p.points is not None)

    @property
    def total(self) -> float:
        return round(self.exact_total, 2)

    @property
    def has_monday(self) -> bool:
        return "Monday" in self.slots


def slot_labels(rules: dict[str, Any]) -> list[str]:
    """Ordered slot labels, e.g. QB, RB1, RB2, WR1, WR2, TE, K, DEF, Wildcard, [Monday]."""
    labels: list[str] = []
    for pos, count in rules["base"].items():
        labels.extend(pos if count == 1 else f"{pos}{i+1}" for i in range(count))
    wc_count = int(rules.get("wildcard", 0))
    if wc_count == 1:
        labels.append("Wildcard")
    else:
        for i in range(wc_count):
            labels.append(f"Wildcard{i+1}")
    if rules.get("mondaySlot"):
        labels.append("Monday")
    return labels


def _base_slot_positions(rules: dict[str, Any]) -> list[tuple[str, str]]:
    out: list[tuple[str, str]] = []
    for pos, count in rules["base"].items():
        for i in range(count):
            out.append((pos if count == 1 else f"{pos}{i+1}", pos))
    return out


def validate_rules(rules: dict[str, Any]) -> list[str]:
    errors: list[str] = []
    if not isinstance(rules, dict):
        return ["slot rules must be a dict"]
    base = rules.get("base")
    if not isinstance(base, dict) or not base:
        errors.append("slot rules require a non-empty 'base' object")
    else:
        for pos, count in base.items():
            if isinstance(count, bool) or not isinstance(count, int) or count < 1:
                errors.append(f"base slot {pos}: count must be a positive int (not bool)")
    wc = rules.get("wildcard", 0)
    if isinstance(wc, bool) or not isinstance(wc, int) or wc < 0:
        errors.append("wildcard count must be a non-negative int (not bool)")
    if "mondaySlot" in rules and not isinstance(rules["mondaySlot"], bool):
        errors.append("mondaySlot must be a bool")
    if "wildcardEligible" in rules and rules["wildcardEligible"] is not None:
        wc_elig = rules["wildcardEligible"]
        if not isinstance(wc_elig, (list, tuple, set)) or len(wc_elig) == 0:
            errors.append(
                "wildcardEligible must be None (unrestricted) or a non-empty collection of position strings"
            )
        elif any(not isinstance(pos, str) or not pos.strip() for pos in wc_elig):
            errors.append("wildcardEligible entries must be non-blank strings")
    return errors


def _check_unique_player_ids(players: list[DecisionPlayer]) -> None:
    seen: set[str] = set()
    dupes: list[str] = []
    for p in players:
        if not p.player_id or not str(p.player_id).strip():
            raise ValueError("player_id must be a non-blank string")
        if p.player_id in seen:
            dupes.append(p.player_id)
        seen.add(p.player_id)
    if dupes:
        raise ValueError(
            f"duplicate player IDs in input: {sorted(set(dupes))}; "
            "each player may occupy at most one slot"
        )


def prune_dominated_players(
    eligible: list[DecisionPlayer],
    rules: dict[str, Any],
    *,
    protected_ids: Optional[set[str]] = None,
) -> list[DecisionPlayer]:
    """Lossless dominance pruning by (position, monday_eligible) equivalence class."""
    base_counts = rules["base"]
    wc_count = int(rules.get("wildcard", 0))
    wc_elig_raw = rules.get("wildcardEligible")
    wc_elig_set = (
        {str(pos).upper() for pos in wc_elig_raw} if wc_elig_raw is not None else None
    )
    monday_on = bool(rules.get("mondaySlot"))
    protected = protected_ids or set()

    buckets: dict[tuple[str, bool], list[DecisionPlayer]] = {}
    kept: list[DecisionPlayer] = []
    for p in eligible:
        if p.player_id in protected:
            kept.append(p)
            continue
        key = (p.position, bool(p.monday_eligible and monday_on))
        buckets.setdefault(key, []).append(p)

    for (pos, is_mnf), group in buckets.items():
        k_base = int(base_counts.get(pos, 0))
        can_wc = wc_count > 0 and (wc_elig_set is None or pos.upper() in wc_elig_set)
        cap = k_base + (wc_count if can_wc else 0) + (1 if is_mnf else 0)
        if cap <= 0:
            continue
        group.sort(
            key=lambda p: (p.points if p.points is not None else float("-inf"), p.player_id),
            reverse=True,
        )
        kept.extend(group[:cap])
    return kept


def enumerate_legal_assignments(
    players: list[DecisionPlayer],
    rules: Optional[dict[str, Any]] = None,
) -> list[Assignment]:
    """Exhaustive oracle enumerating every labeled legal distinct-player assignment."""
    rules = DEFAULT_SLOT_RULES if rules is None else rules
    errors = validate_rules(rules)
    if errors:
        raise ValueError("invalid slot rules: " + "; ".join(errors))
    _check_unique_player_ids(players)

    eligible = [p for p in players if p.eligible]
    by_pos: dict[str, list[DecisionPlayer]] = {}
    for p in eligible:
        by_pos.setdefault(p.position, []).append(p)
    for pos in by_pos:
        by_pos[pos].sort(key=lambda p: (-(p.points or 0.0), p.player_id))

    base_slots = _base_slot_positions(rules)
    wildcard_count = int(rules.get("wildcard", 0))
    monday_on = bool(rules.get("mondaySlot"))
    wc_elig_raw = rules.get("wildcardEligible")
    wc_elig_set = (
        {str(pos).upper() for pos in wc_elig_raw} if wc_elig_raw is not None else None
    )
    wc_labels = (
        ["Wildcard"]
        if wildcard_count == 1
        else [f"Wildcard{i+1}" for i in range(wildcard_count)]
    )

    per_position_options: list[tuple[list[str], list[tuple[DecisionPlayer, ...]]]] = []
    pos_groups: dict[str, list[str]] = {}
    for label, pos in base_slots:
        pos_groups.setdefault(pos, []).append(label)
    for pos, labels in pos_groups.items():
        pool = by_pos.get(pos, [])
        combos = list(itertools.permutations(pool, len(labels)))
        if not combos:
            return []
        per_position_options.append((labels, combos))

    assignments: list[Assignment] = []
    option_lists = [c for _, c in per_position_options]
    label_lists = [l for l, _ in per_position_options]

    for base_choice in itertools.product(*option_lists):
        slots: dict[str, DecisionPlayer] = {}
        used: set[str] = set()
        for labels, chosen in zip(label_lists, base_choice):
            for label, player in zip(labels, chosen):
                slots[label] = player
                used.add(player.player_id)

        remaining = [p for p in eligible if p.player_id not in used]
        wc_pool = (
            [p for p in remaining if p.position.upper() in wc_elig_set]
            if wc_elig_set is not None
            else remaining
        )
        if wildcard_count:
            if len(wc_pool) < wildcard_count:
                continue
            wildcard_options = list(itertools.permutations(wc_pool, wildcard_count))
        else:
            wildcard_options = [()]

        for wc in wildcard_options:
            wc_ids = {p.player_id for p in wc}
            after_wc = [p for p in remaining if p.player_id not in wc_ids]

            monday_choices: list[Optional[DecisionPlayer]] = [None]
            if monday_on:
                monday_choices += [p for p in after_wc if p.monday_eligible]

            for monday in monday_choices:
                full = dict(slots)
                for label, p in zip(wc_labels, wc):
                    full[label] = p
                if monday is not None:
                    full["Monday"] = monday
                assignments.append(Assignment(slots=full))
    return assignments


def enumerate_unique_assignments(
    players: list[DecisionPlayer],
    rules: Optional[dict[str, Any]] = None,
    *,
    prune: bool = True,
) -> list[Assignment]:
    """Symmetry-reduced enumeration via itertools.combinations and optional pruning."""
    rules = DEFAULT_SLOT_RULES if rules is None else rules
    errors = validate_rules(rules)
    if errors:
        raise ValueError("invalid slot rules: " + "; ".join(errors))
    _check_unique_player_ids(players)

    eligible = [p for p in players if p.eligible]
    if prune:
        eligible = prune_dominated_players(eligible, rules)

    by_pos: dict[str, list[DecisionPlayer]] = {}
    for p in eligible:
        by_pos.setdefault(p.position, []).append(p)
    for pos in by_pos:
        by_pos[pos].sort(key=lambda p: (-(p.points or 0.0), p.player_id))

    base_slots = _base_slot_positions(rules)
    wildcard_count = int(rules.get("wildcard", 0))
    monday_on = bool(rules.get("mondaySlot"))
    wc_elig_raw = rules.get("wildcardEligible")
    wc_elig_set = (
        {str(pos).upper() for pos in wc_elig_raw} if wc_elig_raw is not None else None
    )
    wc_labels = (
        ["Wildcard"]
        if wildcard_count == 1
        else [f"Wildcard{i+1}" for i in range(wildcard_count)]
    )

    per_position_options: list[tuple[list[str], list[tuple[DecisionPlayer, ...]]]] = []
    pos_groups: dict[str, list[str]] = {}
    for label, pos in base_slots:
        pos_groups.setdefault(pos, []).append(label)
    for pos, labels in pos_groups.items():
        pool = by_pos.get(pos, [])
        combos = list(itertools.combinations(pool, len(labels)))
        if not combos:
            return []
        per_position_options.append((labels, combos))

    assignments: list[Assignment] = []
    option_lists = [c for _, c in per_position_options]
    label_lists = [l for l, _ in per_position_options]

    for base_choice in itertools.product(*option_lists):
        slots: dict[str, DecisionPlayer] = {}
        used: set[str] = set()
        for labels, chosen in zip(label_lists, base_choice):
            for label, player in zip(labels, chosen):
                slots[label] = player
                used.add(player.player_id)

        remaining = [p for p in eligible if p.player_id not in used]
        wc_pool = (
            [p for p in remaining if p.position.upper() in wc_elig_set]
            if wc_elig_set is not None
            else remaining
        )
        if wildcard_count:
            if len(wc_pool) < wildcard_count:
                continue
            wildcard_options = list(itertools.combinations(wc_pool, wildcard_count))
        else:
            wildcard_options = [()]

        for wc in wildcard_options:
            wc_ids = {p.player_id for p in wc}
            after_wc = [p for p in remaining if p.player_id not in wc_ids]

            monday_choices: list[Optional[DecisionPlayer]] = [None]
            if monday_on:
                monday_choices += [p for p in after_wc if p.monday_eligible]

            for monday in monday_choices:
                full = dict(slots)
                for label, p in zip(wc_labels, wc):
                    full[label] = p
                if monday is not None:
                    full["Monday"] = monday
                assignments.append(Assignment(slots=full))
    return assignments


def solve_fast(
    players: list[DecisionPlayer],
    rules: Optional[dict[str, Any]] = None,
    *,
    locked_slots: Optional[dict[str, str]] = None,
) -> dict[str, Any]:
    """Exact O(n * s * 2^s) slot-mask dynamic programming lineup optimizer."""
    rules = DEFAULT_SLOT_RULES if rules is None else rules
    errors = validate_rules(rules)
    if errors:
        raise ValueError("invalid slot rules: " + "; ".join(errors))
    _check_unique_player_ids(players)

    all_labels = slot_labels(rules)
    base_slot_map = dict(_base_slot_positions(rules))
    wc_elig_raw = rules.get("wildcardEligible")
    wc_elig_set = (
        {str(pos).upper() for pos in wc_elig_raw} if wc_elig_raw is not None else None
    )

    ineligible = [p for p in players if not p.eligible]
    eligible = [p for p in players if p.eligible]
    by_id = {p.player_id: p for p in players}

    fixed_slots: dict[str, DecisionPlayer] = {}
    locked_pids: set[str] = set()
    if locked_slots:
        expected_set = set(all_labels)
        for label, pid in locked_slots.items():
            if label not in expected_set:
                raise ValueError(f"locked slot {label!r} is not a valid slot label")
            if pid not in by_id:
                raise ValueError(f"locked player id {pid!r} not in player pool")
            if pid in locked_pids:
                raise ValueError(f"locked player id {pid!r} assigned to multiple slots")
            p = by_id[pid]
            if not p.eligible:
                raise ValueError(f"locked player {pid!r} is ineligible")
            if label == "Monday":
                if not p.monday_eligible:
                    raise ValueError(f"locked Monday player {pid!r} is not monday_eligible")
            elif label.startswith("Wildcard"):
                if wc_elig_set is not None and p.position.upper() not in wc_elig_set:
                    raise ValueError(
                        f"locked {label} player {pid!r} ({p.position}) not in wildcardEligible"
                    )
            else:
                req_pos = base_slot_map[label]
                if p.position != req_pos:
                    raise ValueError(
                        f"locked {label} player {pid!r} is {p.position}, expected {req_pos}"
                    )
            fixed_slots[label] = p
            locked_pids.add(pid)

    open_labels = [l for l in all_labels if l not in fixed_slots]
    open_players = [p for p in eligible if p.player_id not in locked_pids]
    if not locked_slots:
        open_players = prune_dominated_players(open_players, rules)
    open_players.sort(key=lambda p: p.player_id)

    monday_bit_idx = open_labels.index("Monday") if "Monday" in open_labels else -1
    required_mask = 0
    for idx, label in enumerate(open_labels):
        if label != "Monday":
            required_mask |= 1 << idx

    player_slot_bits: list[list[int]] = []
    for p in open_players:
        bits: list[int] = []
        p_pos_upper = p.position.upper()
        for idx, label in enumerate(open_labels):
            if label == "Monday":
                if p.monday_eligible:
                    bits.append(idx)
            elif label.startswith("Wildcard"):
                if wc_elig_set is None or p_pos_upper in wc_elig_set:
                    bits.append(idx)
            else:
                if p.position == base_slot_map[label]:
                    bits.append(idx)
        player_slot_bits.append(bits)

    fixed_pts = [p.points for p in fixed_slots.values() if p.points is not None]
    fixed_ids = tuple(sorted((p.player_id for p in fixed_slots.values()), reverse=True))
    fixed_pairs = tuple((lbl, p) for lbl, p in fixed_slots.items())
    dp: dict[int, tuple[float, tuple[str, ...], tuple[tuple[str, DecisionPlayer], ...]]] = {
        0: (math.fsum(fixed_pts), fixed_ids, fixed_pairs)
    }

    states_evaluated = 0
    for p, bits in zip(open_players, player_slot_bits):
        if not bits:
            continue
        p_id = p.player_id
        layer_items = list(dp.items())
        for mask, (_, cur_ids, cur_pairs) in layer_items:
            for bit_idx in bits:
                bit = 1 << bit_idx
                if mask & bit:
                    continue
                states_evaluated += 1
                new_mask = mask | bit
                new_pairs = cur_pairs + ((open_labels[bit_idx], p),)
                new_total = math.fsum(
                    pl.points for _, pl in new_pairs if pl.points is not None
                )
                new_ids = tuple(sorted(cur_ids + (p_id,), reverse=True))
                prev = dp.get(new_mask)
                if prev is None or (new_total, new_ids) > (prev[0], prev[1]):
                    dp[new_mask] = (new_total, new_ids, new_pairs)

    candidate_masks = [required_mask]
    if monday_bit_idx >= 0:
        candidate_masks.append(required_mask | (1 << monday_bit_idx))

    best_state = None
    for m in candidate_masks:
        st = dp.get(m)
        if st is not None:
            if best_state is None or (st[0], st[1]) > (best_state[0], best_state[1]):
                best_state = st

    if best_state is None:
        return {
            "ok": False,
            "reason": "no legal assignment: required base/wildcard slots cannot be "
                      "filled from eligible (scorable) players",
            "solver": "slot_mask_dp",
            "statesEvaluated": states_evaluated,
            "ineligible": [
                {"playerId": p.player_id, "name": p.name, "position": p.position,
                 "reason": p.ineligible_reason or "unscorable (missing inputs, not zero)"}
                for p in ineligible
            ],
        }

    best_assignment = Assignment(slots=dict(best_state[2]))
    return {
        "ok": True,
        "solver": "slot_mask_dp",
        "statesEvaluated": states_evaluated,
        "optimal": best_assignment,
        "exactTotal": best_assignment.exact_total,
        "totalPoints": best_assignment.total,
        "starterCount": len(best_assignment.slots),
        "mondayFilled": best_assignment.has_monday,
        "ineligible": [
            {"playerId": p.player_id, "name": p.name, "position": p.position,
             "reason": p.ineligible_reason or "unscorable (missing inputs, not zero)"}
            for p in ineligible
        ],
    }


def solve(
    players: list[DecisionPlayer],
    rules: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    """Exhaustive oracle solver comparing exact math.fsum totals before rounding."""
    rules = DEFAULT_SLOT_RULES if rules is None else rules
    assignments = enumerate_legal_assignments(players, rules)
    if not assignments:
        return {
            "ok": False,
            "reason": "no legal assignment: a required base slot cannot be "
                      "filled from eligible (scorable) players",
            "legalAssignmentCount": 0,
        }
    best = max(
        assignments,
        key=lambda a: (a.exact_total, tuple(sorted(a.player_ids, reverse=True))),
    )
    ineligible = [p for p in players if not p.eligible]
    return {
        "ok": True,
        "legalAssignmentCount": len(assignments),
        "optimal": best,
        "exactTotal": best.exact_total,
        "totalPoints": best.total,
        "starterCount": len(best.slots),
        "mondayFilled": best.has_monday,
        "ineligible": [
            {"playerId": p.player_id, "name": p.name, "position": p.position,
             "reason": p.ineligible_reason or "unscorable (missing inputs, not zero)"}
            for p in ineligible
        ],
    }


def monday_opportunity_report(
    players: list[DecisionPlayer],
    rules: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    """Quantify the marginal value of an optional Monday-night starter slot."""
    rules = DEFAULT_SLOT_RULES if rules is None else rules
    with_monday = solve_fast(players, rules)
    no_monday_rules = dict(rules, mondaySlot=False)
    without_monday = solve_fast(players, no_monday_rules)

    report: dict[str, Any] = {
        "withMonday": {
            "ok": with_monday["ok"],
            "total": with_monday.get("totalPoints"),
            "mondayFilled": with_monday.get("mondayFilled"),
        },
        "withoutMondaySlot": {
            "ok": without_monday["ok"],
            "total": without_monday.get("totalPoints"),
        },
    }
    if with_monday["ok"] and with_monday.get("mondayFilled"):
        monday_player = with_monday["optimal"].slots["Monday"]
        without_ids = (
            set(without_monday["optimal"].player_ids)
            if without_monday["ok"]
            else set()
        )
        net_gain = round(
            (with_monday["exactTotal"] or 0.0) - (without_monday.get("exactTotal") or 0.0),
            2,
        )
        redistribution_cost = round((monday_player.points or 0.0) - net_gain, 2)
        report["mondayPlayer"] = {
            "playerId": monday_player.player_id,
            "name": monday_player.name,
            "points": monday_player.points,
            "doubleUsed": False,
        }
        report["foregoneValue"] = {
            "definition": "Net lineup gain from enabling the optional Monday slot "
                          "under the distinct-player constraint.",
            "mondayPlayerDisplacedFromNonMondayOptimum": monday_player.player_id in without_ids,
            "netGainVsNoMondayOptimum": net_gain,
            "redistributionCost": redistribution_cost,
        }
    else:
        report["mondayPlayer"] = None
        report["note"] = (
            "Monday slot disabled by slot rules"
            if not rules.get("mondaySlot")
            else "optional Monday slot left empty (no positive-value distinct Monday player available)"
        )
    return report


def alternatives_to_current(
    players: list[DecisionPlayer],
    current: dict[str, str],
    rules: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    """Score a current lineup, verify legality, and compute single-slot swap alternatives."""
    rules = DEFAULT_SLOT_RULES if rules is None else rules
    by_id = {p.player_id: p for p in players}
    problems: list[str] = []
    seen: set[str] = set()
    slots: dict[str, DecisionPlayer] = {}
    expected_labels = set(slot_labels(rules))
    wc_elig_raw = rules.get("wildcardEligible")
    wc_elig_set = (
        {str(pos).upper() for pos in wc_elig_raw} if wc_elig_raw is not None else None
    )

    for label, pid in current.items():
        if label not in expected_labels:
            problems.append(f"unknown slot label {label!r}")
            continue
        p = by_id.get(pid)
        if p is None:
            problems.append(f"{label}: player id {pid!r} not in evaluated pool")
            continue
        if pid in seen:
            problems.append(f"{label}: player {p.name} occupies more than one slot")
            continue
        seen.add(pid)
        if label == "Wildcard" or label.startswith("Wildcard"):
            if wc_elig_set is not None and p.position.upper() not in wc_elig_set:
                problems.append(
                    f"{label}: {p.name} ({p.position}) not in wildcardEligible {sorted(wc_elig_set)}"
                )
        elif label == "Monday":
            if not p.monday_eligible:
                problems.append(f"Monday: {p.name} is not marked Monday-night eligible")
        else:
            base_pos = label.rstrip("0123456789")
            if p.position != base_pos:
                problems.append(f"{label}: {p.name} is {p.position}, not {base_pos}")
        if not p.eligible:
            problems.append(
                f"{label}: {p.name} is ineligible ({p.ineligible_reason or 'unscorable'})"
            )
        slots[label] = p

    missing_required = [l for l in expected_labels - {"Monday"} if l not in current]
    if missing_required:
        problems.append(f"required slots not supplied: {sorted(missing_required)}")

    current_assignment = Assignment(slots=slots) if not problems else None
    optimum = solve_fast(players, rules)

    swaps: list[dict[str, Any]] = []
    if current_assignment is not None:
        current_total = current_assignment.total
        for label, starter in sorted(slots.items()):
            best_alt: Optional[DecisionPlayer] = None
            best_delta = 0.0
            for cand in players:
                if not cand.eligible or cand.player_id in seen:
                    continue
                if label == "Monday":
                    if not cand.monday_eligible:
                        continue
                elif label.startswith("Wildcard"):
                    if wc_elig_set is not None and cand.position.upper() not in wc_elig_set:
                        continue
                else:
                    if cand.position != starter.position:
                        continue
                delta = round((cand.points or 0.0) - (starter.points or 0.0), 2)
                if (
                    best_alt is None
                    or delta > best_delta
                    or (delta == best_delta and cand.player_id < best_alt.player_id)
                ):
                    best_alt, best_delta = cand, delta
            if best_alt is not None:
                swaps.append({
                    "slot": label,
                    "current": {
                        "playerId": starter.player_id,
                        "name": starter.name,
                        "points": starter.points,
                    },
                    "bestAlternative": {
                        "playerId": best_alt.player_id,
                        "name": best_alt.name,
                        "points": best_alt.points,
                    },
                    "delta": best_delta,
                    "newTotalIfSwapped": round(current_total + best_delta, 2),
                })

    return {
        "legality": {"legal": not problems, "problems": problems},
        "current": (
            {
                "slots": {
                    label: {
                        "playerId": p.player_id,
                        "name": p.name,
                        "position": p.position,
                        "points": p.points,
                        "scoreStatus": p.score_status,
                    }
                    for label, p in slots.items()
                },
                "total": current_assignment.total if current_assignment else None,
            }
            if slots
            else None
        ),
        "singleSlotAlternatives": sorted(swaps, key=lambda s: -s["delta"]),
        "optimalComparison": (
            {
                "optimalTotal": optimum.get("totalPoints"),
                "optimalSlots": (
                    {
                        label: {"playerId": p.player_id, "name": p.name, "points": p.points}
                        for label, p in optimum["optimal"].slots.items()
                    }
                    if optimum["ok"]
                    else None
                ),
                "deltaOptimalMinusCurrent": (
                    round(optimum["totalPoints"] - current_assignment.total, 2)
                    if optimum["ok"] and current_assignment is not None
                    else None
                ),
            }
            if optimum
            else None
        ),
    }
