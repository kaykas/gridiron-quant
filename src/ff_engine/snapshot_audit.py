"""Zero-leakage pre-kickoff projection snapshots, fair vendor audit, and coverage volatility fitter.

Retrospective API pulls contaminate projection benchmarks because platforms
overwrite projections after games kick off. This module enforces a strict
``captured_at < first_kickoff`` fairness gate with SHA-256 provenance, evaluates
candidate projection feeds against an adoption rule, and calibrates positional
Monte Carlo volatilities by empirical 68.3% coverage.
"""
from __future__ import annotations

import hashlib
import json
import math
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple


def _parse_iso_utc(ts: str) -> datetime:
    raw = ts.strip()
    if raw.endswith("Z"):
        raw = raw[:-1] + "+00:00"
    dt = datetime.fromisoformat(raw)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def write_projection_snapshot(
    out_path: str | Path,
    *,
    season: int,
    week: int,
    source: str,
    first_kickoff_utc: str,
    records: Sequence[Mapping[str, Any]],
    captured_at_utc: Optional[str] = None,
) -> Dict[str, Any]:
    """Write a SHA-256 provenanced projection snapshot to disk."""
    captured = captured_at_utc or datetime.now(timezone.utc).isoformat(timespec="seconds")
    rec_list = [dict(r) for r in records]
    canonical_records = json.dumps(rec_list, sort_keys=True, separators=(",", ":")).encode("utf-8")
    records_sha = hashlib.sha256(canonical_records).hexdigest()

    is_pre_kickoff = _parse_iso_utc(captured) < _parse_iso_utc(first_kickoff_utc)

    envelope = {
        "schema": "gridiron-quant-snapshot-v1",
        "season": int(season),
        "week": int(week),
        "source": str(source),
        "captured_at": captured,
        "first_kickoff": first_kickoff_utc,
        "is_pre_kickoff": is_pre_kickoff,
        "record_count": len(rec_list),
        "records_sha256": records_sha,
        "records": rec_list,
    }

    target = Path(out_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(envelope, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return envelope


def verify_snapshot_integrity(snapshot: Mapping[str, Any]) -> Tuple[bool, str]:
    """Verify SHA-256 record integrity and strict pre-kickoff timestamp fairness."""
    records = snapshot.get("records")
    if not isinstance(records, list):
        return False, "missing records array"
    canonical = json.dumps(records, sort_keys=True, separators=(",", ":")).encode("utf-8")
    digest = hashlib.sha256(canonical).hexdigest()
    expected = str(snapshot.get("records_sha256") or "")
    if expected and digest != expected:
        return False, f"sha256 mismatch (expected {expected[:12]}, got {digest[:12]})"

    captured = snapshot.get("captured_at")
    kickoff = snapshot.get("first_kickoff")
    if not captured or not kickoff:
        return False, "missing captured_at or first_kickoff"
    if _parse_iso_utc(str(captured)) >= _parse_iso_utc(str(kickoff)):
        return False, "post-kickoff snapshot rejected (captured_at >= first_kickoff)"
    return True, "ok"


def audit_fair_snapshots(
    weekly_bundles: Sequence[Mapping[str, Any]],
    *,
    baseline_source: str = "baseline",
    candidate_source: str = "candidate",
    min_wins_in_window: int = 3,
    window_weeks: int = 4,
    max_position_regression: float = 0.30,
    min_position_n: int = 8,
) -> Dict[str, Any]:
    """Compare baseline vs. candidate snapshots strictly over verified pre-kickoff weeks.

    Each item in ``weekly_bundles`` contains:
      - ``week``: int
      - ``actuals``: mapping of ``player_id -> actual_points``
      - ``positions``: optional mapping of ``player_id -> position``
      - ``snapshots``: mapping of ``source_name -> snapshot_envelope``
    """
    week_reports: List[Dict[str, Any]] = []
    fair_weeks: List[Dict[str, Any]] = []
    agg_err: Dict[str, List[float]] = {baseline_source: [], candidate_source: []}
    pos_err: Dict[str, Dict[str, List[float]]] = {
        baseline_source: defaultdict(list),
        candidate_source: defaultdict(list),
    }

    for bundle in sorted(weekly_bundles, key=lambda b: int(b["week"])):
        wk = int(bundle["week"])
        snaps = bundle.get("snapshots") or {}
        actuals = bundle.get("actuals") or {}
        positions = bundle.get("positions") or {}

        base_snap = snaps.get(baseline_source)
        cand_snap = snaps.get(candidate_source)
        if not base_snap or not cand_snap:
            week_reports.append({"week": wk, "fair": False, "reason": "missing snapshot"})
            continue

        ok_b, msg_b = verify_snapshot_integrity(base_snap)
        if not ok_b:
            week_reports.append({"week": wk, "fair": False, "reason": f"{baseline_source}: {msg_b}"})
            continue
        ok_c, msg_c = verify_snapshot_integrity(cand_snap)
        if not ok_c:
            week_reports.append({"week": wk, "fair": False, "reason": f"{candidate_source}: {msg_c}"})
            continue

        base_map = {str(r["player_id"]): r for r in base_snap["records"] if r.get("points") is not None}
        cand_map = {str(r["player_id"]): r for r in cand_snap["records"] if r.get("points") is not None}
        matched_ids = sorted(set(base_map) & set(cand_map) & set(actuals))
        if not matched_ids:
            week_reports.append({"week": wk, "fair": False, "reason": "zero matched players"})
            continue

        b_errs: List[float] = []
        c_errs: List[float] = []
        for pid in matched_ids:
            act = float(actuals[pid])
            be = abs(act - float(base_map[pid]["points"]))
            ce = abs(act - float(cand_map[pid]["points"]))
            b_errs.append(be)
            c_errs.append(ce)
            agg_err[baseline_source].append(be)
            agg_err[candidate_source].append(ce)
            pos = str(positions.get(pid) or base_map[pid].get("position") or "UNK").upper()
            pos_err[baseline_source][pos].append(be)
            pos_err[candidate_source][pos].append(ce)

        b_mae = round(sum(b_errs) / len(b_errs), 4)
        c_mae = round(sum(c_errs) / len(c_errs), 4)
        row = {
            "week": wk,
            "fair": True,
            "n": len(matched_ids),
            "baseline_mae": b_mae,
            "candidate_mae": c_mae,
            "candidate_won": c_mae < b_mae,
        }
        week_reports.append(row)
        fair_weeks.append(row)

    recent = fair_weeks[-window_weeks:] if window_weeks > 0 else fair_weeks
    recent_wins = sum(1 for r in recent if r["candidate_won"])

    by_position: Dict[str, Dict[str, Any]] = {}
    worst_pos_gap = 0.0
    for pos in sorted(pos_err[baseline_source].keys()):
        b_list = pos_err[baseline_source][pos]
        c_list = pos_err[candidate_source][pos]
        b_m = sum(b_list) / len(b_list)
        c_m = sum(c_list) / len(c_list)
        gap = round(c_m - b_m, 4)
        by_position[pos] = {
            "n": len(b_list),
            "baseline_mae": round(b_m, 4),
            "candidate_mae": round(c_m, 4),
            "delta": gap,
        }
        if len(b_list) >= min_position_n and gap > worst_pos_gap:
            worst_pos_gap = gap

    adoption_passed = (
        len(recent) >= window_weeks
        and recent_wins >= min_wins_in_window
        and worst_pos_gap <= max_position_regression
    )

    n_total = len(agg_err[baseline_source])
    return {
        "baseline_source": baseline_source,
        "candidate_source": candidate_source,
        "fair_week_count": len(fair_weeks),
        "total_matched_player_weeks": n_total,
        "aggregate_baseline_mae": round(sum(agg_err[baseline_source]) / n_total, 4) if n_total else None,
        "aggregate_candidate_mae": round(sum(agg_err[candidate_source]) / n_total, 4) if n_total else None,
        "candidate_week_wins": sum(1 for r in fair_weeks if r["candidate_won"]),
        "recent_window_wins": recent_wins,
        "recent_window_size": len(recent),
        "worst_position_regression": round(worst_pos_gap, 4),
        "adoption_rule_met": adoption_passed,
        "by_position": by_position,
        "weeks": week_reports,
    }


def fit_coverage_volatilities(
    observations: Sequence[Mapping[str, Any]],
    *,
    target_coverage: float = 0.6827,
    min_proj: float = 0.5,
) -> Dict[str, Dict[str, Any]]:
    """Calibrate per-position CV so ``target_coverage`` of outcomes fall within +/-1 sd.

    Each observation requires ``position``, ``projected``, and ``actual``.
    """
    by_pos: Dict[str, List[float]] = defaultdict(list)
    for row in observations:
        proj = float(row["projected"])
        if proj < min_proj:
            continue
        act = float(row["actual"])
        pos = str(row["position"]).strip().upper()
        if pos == "PK":
            pos = "K"
        elif pos in ("DST", "D/ST", "DEFENSE"):
            pos = "DEF"
        by_pos[pos].append(abs(act - proj) / proj)

    out: Dict[str, Dict[str, Any]] = {}
    for pos, ratios in sorted(by_pos.items()):
        ratios.sort()
        idx = min(len(ratios) - 1, max(0, int(math.ceil(target_coverage * len(ratios))) - 1))
        cv = round(ratios[idx], 2)
        achieved = sum(1 for r in ratios if r <= cv) / len(ratios)
        out[pos] = {
            "n": len(ratios),
            "fitted_cv": cv,
            "achieved_coverage": round(achieved, 4),
        }
    return out
