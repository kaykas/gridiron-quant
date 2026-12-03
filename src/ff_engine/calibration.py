"""Unified, declarative projection calibration and walk-forward evaluation.

Consolidates multi-source blending, playing-time-scaled QB bias adjustment,
Empirical Bayes shrinkage for low-SNR positions (K, DEF), and validated
defense opponent implied-total residuals into a single pure model pipeline.
Offensive Vegas multipliers and unvalidated market momentum default to 0.0
(logged in shadow metadata only).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple


def _norm_pos(pos: str) -> str:
    p = (pos or "").strip().upper()
    if p == "PK":
        return "K"
    if p in ("DST", "D/ST", "DEFENSE"):
        return "DEF"
    return p


@dataclass(frozen=True)
class CalibrationProfile:
    """Declarative configuration for the unified projection calibration model."""

    name: str
    sleeper_weight: float = 1.0
    mfl_weight: float = 0.0
    position_sleeper_weights: Mapping[str, float] = field(default_factory=dict)
    qb_shift: float = -5.0
    scale_qb_shift_by_playing_time: bool = True
    qb_shift_scale_ref: float = 15.0
    shrinkage_alpha: Mapping[str, float] = field(default_factory=dict)
    position_means: Mapping[str, float] = field(
        default_factory=lambda: {"K": 8.5, "DEF": 7.5}
    )
    def_opp_itt_enabled: bool = True
    def_opp_itt_slope: float = 0.35
    def_opp_itt_center: float = 22.0
    def_opp_itt_clamp: float = 3.0
    offensive_vegas_weight: float = 0.0
    momentum_weight: float = 0.0
    allow_negative_projections: bool = True

    def sleeper_weight_for(self, position: str) -> float:
        pos = _norm_pos(position)
        if pos in self.position_sleeper_weights:
            return float(self.position_sleeper_weights[pos])
        return float(self.sleeper_weight)

    def mfl_weight_for(self, position: str) -> float:
        pos = _norm_pos(position)
        if pos in self.position_sleeper_weights:
            return max(0.0, 1.0 - float(self.position_sleeper_weights[pos]))
        return float(self.mfl_weight)


PRESET_SLEEPER_ONLY = CalibrationProfile(
    name="sleeper_only",
    sleeper_weight=1.0,
    mfl_weight=0.0,
    qb_shift=-5.0,
    scale_qb_shift_by_playing_time=True,
    qb_shift_scale_ref=15.0,
    shrinkage_alpha={"K": 0.90, "DEF": 0.50},
    position_means={"K": 8.5, "DEF": 7.5},
    def_opp_itt_enabled=True,
    def_opp_itt_slope=0.35,
    def_opp_itt_center=22.0,
    def_opp_itt_clamp=3.0,
    offensive_vegas_weight=0.0,
    momentum_weight=0.0,
)

PRESET_EMPIRICAL_BLEND_75_25 = CalibrationProfile(
    name="empirical_blend_75_25",
    sleeper_weight=0.75,
    mfl_weight=0.25,
    qb_shift=-5.0,
    scale_qb_shift_by_playing_time=True,
    qb_shift_scale_ref=15.0,
    shrinkage_alpha={"K": 0.90, "DEF": 0.50},
    position_means={"K": 8.5, "DEF": 7.5},
    def_opp_itt_enabled=True,
    def_opp_itt_slope=0.35,
    def_opp_itt_center=22.0,
    def_opp_itt_clamp=3.0,
    offensive_vegas_weight=0.0,
    momentum_weight=0.0,
)

PRESET_MFL_QB_SHIFTED = CalibrationProfile(
    name="mfl_qb_shifted",
    sleeper_weight=0.0,
    mfl_weight=1.0,
    qb_shift=-5.0,
    scale_qb_shift_by_playing_time=True,
    qb_shift_scale_ref=15.0,
    shrinkage_alpha={},
    def_opp_itt_enabled=True,
    def_opp_itt_slope=0.35,
    def_opp_itt_center=22.0,
    def_opp_itt_clamp=3.0,
    offensive_vegas_weight=0.0,
    momentum_weight=0.0,
)

PRESET_RAW_MFL = CalibrationProfile(
    name="raw_mfl",
    sleeper_weight=0.0,
    mfl_weight=1.0,
    qb_shift=0.0,
    scale_qb_shift_by_playing_time=False,
    shrinkage_alpha={},
    def_opp_itt_enabled=False,
    offensive_vegas_weight=0.0,
    momentum_weight=0.0,
)

PRESETS: Dict[str, CalibrationProfile] = {
    "sleeper_only": PRESET_SLEEPER_ONLY,
    "empirical_blend_75_25": PRESET_EMPIRICAL_BLEND_75_25,
    "mfl_qb_shifted": PRESET_MFL_QB_SHIFTED,
    "raw_mfl": PRESET_RAW_MFL,
}


def get_preset(name: str) -> CalibrationProfile:
    if name not in PRESETS:
        raise KeyError(f"unknown calibration preset {name!r}; expected one of {sorted(PRESETS)}")
    return PRESETS[name]


@dataclass(frozen=True)
class CalibrationInput:
    """Single player-week input to ``CalibrationPipeline``."""

    player_id: str
    position: str
    mfl_projection: Optional[float] = None
    sleeper_projection: Optional[float] = None
    opp_itt: Optional[float] = None
    has_vegas_line: bool = False
    raw_vegas_delta: float = 0.0
    raw_momentum_delta: float = 0.0
    actual_points: Optional[float] = None
    week: Optional[int] = None


@dataclass(frozen=True)
class CalibrationOutput:
    """Single player-week calibrated forecast with active and shadow breakdowns."""

    player_id: str
    position: str
    profile_name: str
    calibrated_points: Optional[float]
    source_used: str
    active_components: Dict[str, float]
    shadow_components: Dict[str, float]
    notes: Tuple[str, ...] = ()


class CalibrationPipeline:
    """Pure, deterministic calibration model producing unified point forecasts."""

    def __init__(self, profile: Optional[CalibrationProfile] = None):
        self.profile = profile or PRESET_SLEEPER_ONLY

    def _adjust_mfl(self, position: str, mfl_val: float) -> Tuple[float, float]:
        pos = _norm_pos(position)
        if pos != "QB" or self.profile.qb_shift == 0.0:
            return mfl_val, 0.0
        if self.profile.scale_qb_shift_by_playing_time and self.profile.qb_shift_scale_ref > 0:
            scale = min(1.0, max(0.0, mfl_val / self.profile.qb_shift_scale_ref))
            shift = self.profile.qb_shift * scale
        else:
            shift = self.profile.qb_shift
        adj = mfl_val + shift
        if not self.profile.allow_negative_projections:
            adj = max(0.0, adj)
        return adj, shift

    def predict(self, inp: CalibrationInput) -> CalibrationOutput:
        pos = _norm_pos(inp.position)
        p = self.profile

        mfl_raw = inp.mfl_projection
        slp_raw = inp.sleeper_projection
        if mfl_raw is not None and not math.isfinite(mfl_raw):
            mfl_raw = None
        if slp_raw is not None and not math.isfinite(slp_raw):
            slp_raw = None

        if mfl_raw is None and slp_raw is None:
            return CalibrationOutput(
                player_id=inp.player_id,
                position=pos,
                profile_name=p.name,
                calibrated_points=None,
                source_used="missing",
                active_components={},
                shadow_components={
                    "raw_vegas_delta": float(inp.raw_vegas_delta),
                    "raw_momentum_delta": float(inp.raw_momentum_delta),
                },
                notes=("MISSING: no valid projection from any configured source",),
            )

        active: Dict[str, float] = {}
        shadow: Dict[str, float] = {
            "raw_vegas_delta": round(float(inp.raw_vegas_delta), 4),
            "raw_momentum_delta": round(float(inp.raw_momentum_delta), 4),
        }
        notes: List[str] = []

        mfl_adj: Optional[float] = None
        if mfl_raw is not None:
            mfl_adj, qb_shift_applied = self._adjust_mfl(pos, float(mfl_raw))
            active["mfl_raw"] = round(float(mfl_raw), 4)
            active["mfl_qb_shift"] = round(qb_shift_applied, 4)
            active["mfl_adjusted"] = round(mfl_adj, 4)

        if slp_raw is not None:
            active["sleeper_raw"] = round(float(slp_raw), 4)

        w_slp = p.sleeper_weight_for(pos)
        w_mfl = p.mfl_weight_for(pos)

        if slp_raw is not None and mfl_adj is not None:
            w_sum = w_slp + w_mfl
            if w_sum <= 0.0 or w_mfl == 0.0:
                base = float(slp_raw)
                source_used = "sleeper_only"
            elif w_slp == 0.0:
                base = float(mfl_adj)
                source_used = "mfl_only"
            else:
                base = (w_slp / w_sum) * float(slp_raw) + (w_mfl / w_sum) * float(mfl_adj)
                source_used = "blend"
        elif slp_raw is not None:
            base = float(slp_raw)
            source_used = "sleeper_only"
            if w_mfl > 0:
                notes.append("fallback: secondary source missing, used primary projection")
        else:
            assert mfl_adj is not None
            base = float(mfl_adj)
            source_used = "mfl_only"
            if w_slp > 0:
                notes.append("fallback: primary source missing, used shifted fallback projection")

        active["base_blended"] = round(base, 4)

        alpha = float(p.shrinkage_alpha.get(pos, 0.0))
        if alpha > 0.0 and pos in p.position_means:
            prior_mean = float(p.position_means[pos])
            shrunk = (1.0 - alpha) * base + alpha * prior_mean
            active["eb_shrinkage_delta"] = round(shrunk - base, 4)
            base = shrunk
            notes.append(f"EB shrinkage ({alpha:.0%} toward {prior_mean:.2f})")
        else:
            active["eb_shrinkage_delta"] = 0.0

        delta_def_itt = 0.0
        if (
            pos == "DEF"
            and p.def_opp_itt_enabled
            and inp.has_vegas_line
            and inp.opp_itt is not None
            and math.isfinite(inp.opp_itt)
        ):
            raw_def_itt = (p.def_opp_itt_center - float(inp.opp_itt)) * p.def_opp_itt_slope
            delta_def_itt = max(-p.def_opp_itt_clamp, min(p.def_opp_itt_clamp, raw_def_itt))
            notes.append(f"DEF Opp-ITT residual ({delta_def_itt:+.2f} pts; opp_itt={inp.opp_itt:.1f})")
        active["def_opp_itt_delta"] = round(delta_def_itt, 4)

        delta_off_vegas = 0.0
        if pos != "DEF" and p.offensive_vegas_weight != 0.0:
            delta_off_vegas = p.offensive_vegas_weight * float(inp.raw_vegas_delta)
        active["offensive_vegas_delta"] = round(delta_off_vegas, 4)

        delta_momentum = 0.0
        if p.momentum_weight != 0.0:
            delta_momentum = p.momentum_weight * float(inp.raw_momentum_delta)
        active["momentum_delta"] = round(delta_momentum, 4)

        total = base + delta_def_itt + delta_off_vegas + delta_momentum
        if not p.allow_negative_projections:
            total = max(0.0, total)

        return CalibrationOutput(
            player_id=inp.player_id,
            position=pos,
            profile_name=p.name,
            calibrated_points=round(total, 2),
            source_used=source_used,
            active_components=active,
            shadow_components=shadow,
            notes=tuple(notes),
        )

    def predict_batch(self, inputs: Sequence[CalibrationInput]) -> List[CalibrationOutput]:
        return [self.predict(inp) for inp in inputs]


def fit_empirical_profile(
    train_records: Sequence[CalibrationInput],
    *,
    name: str = "walk_forward_fitted",
    k_shrinkage: float = 0.85,
    def_shrinkage: float = 0.50,
    enable_def_opp_itt: bool = True,
) -> CalibrationProfile:
    """Fit a constrained, leakage-free CalibrationProfile strictly on training records."""
    qb_resids: List[float] = []
    pos_actuals: Dict[str, List[float]] = {"K": [], "DEF": []}
    matched_offense: List[Tuple[str, float, float, float]] = []

    for r in train_records:
        if r.actual_points is None or not math.isfinite(r.actual_points):
            continue
        pos = _norm_pos(r.position)
        act = float(r.actual_points)
        if pos in pos_actuals:
            pos_actuals[pos].append(act)
        if pos == "QB" and r.mfl_projection is not None and math.isfinite(r.mfl_projection):
            qb_resids.append(act - float(r.mfl_projection))
        if (
            pos in ("QB", "RB", "WR", "TE")
            and r.mfl_projection is not None
            and r.sleeper_projection is not None
            and math.isfinite(r.mfl_projection)
            and math.isfinite(r.sleeper_projection)
        ):
            matched_offense.append((pos, float(r.mfl_projection), float(r.sleeper_projection), act))

    if qb_resids:
        n_qb = len(qb_resids)
        mean_resid = math.fsum(qb_resids) / n_qb
        qb_shift = (n_qb / (n_qb + 20.0)) * mean_resid
    else:
        qb_shift = 0.0

    pos_means: Dict[str, float] = {
        "K": (math.fsum(pos_actuals["K"]) / len(pos_actuals["K"])) if pos_actuals["K"] else 8.5,
        "DEF": (math.fsum(pos_actuals["DEF"]) / len(pos_actuals["DEF"])) if pos_actuals["DEF"] else 7.5,
    }

    best_w = 1.0
    if matched_offense:
        best_mae = float("inf")
        for w in (0.0, 0.25, 0.50, 0.75, 1.0):
            errs = []
            for pos, mfl, slp, act in matched_offense:
                mfl_adj = mfl + (qb_shift * min(1.0, max(0.0, mfl / 15.0)) if pos == "QB" else 0.0)
                pred = w * slp + (1.0 - w) * mfl_adj
                errs.append(abs(pred - act))
            mae = math.fsum(errs) / len(errs)
            if mae < best_mae:
                best_mae = mae
                best_w = w

    return CalibrationProfile(
        name=name,
        sleeper_weight=best_w,
        mfl_weight=round(1.0 - best_w, 4),
        qb_shift=round(qb_shift, 4),
        scale_qb_shift_by_playing_time=True,
        qb_shift_scale_ref=15.0,
        shrinkage_alpha={"K": k_shrinkage, "DEF": def_shrinkage},
        position_means=pos_means,
        def_opp_itt_enabled=enable_def_opp_itt,
        def_opp_itt_slope=0.35,
        def_opp_itt_center=22.0,
        def_opp_itt_clamp=3.0,
        offensive_vegas_weight=0.0,
        momentum_weight=0.0,
    )


def walk_forward_evaluate(
    records_by_week: Mapping[int, Sequence[CalibrationInput]],
    profile_or_fitter: CalibrationProfile | Callable[[Sequence[CalibrationInput]], CalibrationProfile],
    *,
    min_train_weeks: int = 1,
) -> Dict[str, Any]:
    """Strictly expanding-window walk-forward evaluation (fit on < t, predict week t)."""
    weeks = sorted(records_by_week.keys())
    if len(weeks) <= min_train_weeks:
        raise ValueError(
            f"need more than min_train_weeks={min_train_weeks} weeks, got {len(weeks)}"
        )

    is_fitter = callable(profile_or_fitter)
    weekly_reports: List[Dict[str, Any]] = []
    all_abs_errs: List[float] = []
    all_sq_errs: List[float] = []
    all_signed_errs: List[float] = []
    by_pos_abs: Dict[str, List[float]] = {}
    by_pos_signed: Dict[str, List[float]] = {}
    n_missing = 0

    for idx in range(min_train_weeks, len(weeks)):
        test_week = weeks[idx]
        train_weeks = weeks[:idx]
        train_rows: List[CalibrationInput] = []
        for tw in train_weeks:
            train_rows.extend(records_by_week[tw])

        profile = profile_or_fitter(train_rows) if is_fitter else profile_or_fitter
        pipeline = CalibrationPipeline(profile)
        test_rows = records_by_week[test_week]
        week_abs: List[float] = []
        week_sq: List[float] = []
        week_signed: List[float] = []
        week_missing = 0

        for row in test_rows:
            if row.actual_points is None or not math.isfinite(row.actual_points):
                continue
            out = pipeline.predict(row)
            if out.calibrated_points is None:
                week_missing += 1
                n_missing += 1
                continue
            err = float(row.actual_points) - out.calibrated_points
            ae = abs(err)
            se = err * err
            week_abs.append(ae)
            week_sq.append(se)
            week_signed.append(err)
            all_abs_errs.append(ae)
            all_sq_errs.append(se)
            all_signed_errs.append(err)
            pos = out.position
            by_pos_abs.setdefault(pos, []).append(ae)
            by_pos_signed.setdefault(pos, []).append(err)

        w_n = len(week_abs)
        weekly_reports.append({
            "week": test_week,
            "train_weeks": list(train_weeks),
            "profile_name": profile.name,
            "fitted_sleeper_weight": profile.sleeper_weight,
            "fitted_qb_shift": profile.qb_shift,
            "n_scored": w_n,
            "n_missing": week_missing,
            "mae": round(math.fsum(week_abs) / w_n, 4) if w_n else None,
            "rmse": round(math.sqrt(math.fsum(week_sq) / w_n), 4) if w_n else None,
            "bias": round(math.fsum(week_signed) / w_n, 4) if w_n else None,
        })

    n_total = len(all_abs_errs)
    by_position = {
        pos: {
            "n": len(errs),
            "mae": round(math.fsum(errs) / len(errs), 4),
            "bias": round(math.fsum(by_pos_signed[pos]) / len(by_pos_signed[pos]), 4),
        }
        for pos, errs in sorted(by_pos_abs.items())
    }
    return {
        "n_eval_weeks": len(weekly_reports),
        "n_scored": n_total,
        "n_missing": n_missing,
        "mae": round(math.fsum(all_abs_errs) / n_total, 4) if n_total else None,
        "rmse": round(math.sqrt(math.fsum(all_sq_errs) / n_total), 4) if n_total else None,
        "bias": round(math.fsum(all_signed_errs) / n_total, 4) if n_total else None,
        "by_position": by_position,
        "weeks": weekly_reports,
    }
