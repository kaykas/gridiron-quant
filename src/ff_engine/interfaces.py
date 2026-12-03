"""Protocol interfaces decoupling the math core from external data providers.

The core engine modules (scoring, calibration, solver, Monte Carlo) never perform
network I/O, read credentials, or depend on platform-specific payloads. External
platform adapters implement these ``typing.Protocol`` contracts.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Mapping, Optional, Protocol, Sequence, runtime_checkable


@dataclass(frozen=True)
class SnapshotMetadata:
    """Immutable provenance envelope attached to every frozen input snapshot."""

    provider: str
    season: int
    week: int
    captured_at_utc: str
    content_hash: str = ""
    schema_version: str = "1.0"
    notes: Dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class LeagueSnapshot:
    """Frozen, provider-agnostic representation of a single league week."""

    metadata: SnapshotMetadata
    rosters: Dict[str, Sequence[Dict[str, Any]]]
    vegas_lines: Sequence[Dict[str, Any]] = ()
    monday_teams: Sequence[str] = ()
    slot_rules: Optional[Dict[str, Any]] = None
    scoring_rules: Optional[Dict[str, Any]] = None


@runtime_checkable
class ProjectionProvider(Protocol):
    """Read-only adapter producing an immutable ``LeagueSnapshot``."""

    provider_name: str

    def fetch_snapshot(
        self,
        *,
        season: int,
        week: int,
        league_id: Optional[str] = None,
    ) -> LeagueSnapshot:
        """Fetch or synthesize a frozen league-week snapshot."""
        ...


@runtime_checkable
class MarketSignalAdapter(Protocol):
    """Optional market signal provider (e.g. spreads, totals, implied totals)."""

    def has_line(self, week: int, team: str) -> bool:
        ...

    def get_implied_team_total(self, week: int, team: str) -> float:
        ...

    def get_opponent_implied_team_total(self, week: int, team: str) -> float:
        ...


@runtime_checkable
class ScoringSystem(Protocol):
    """Pure stat-line scorer mapping component stats to fantasy points."""

    def score_player(
        self,
        position: str,
        stat: Dict[str, Any],
        rules: Optional[Dict[str, Any]] = None,
    ) -> Any:
        ...


@runtime_checkable
class WeekSimulator(Protocol):
    """Stochastic league-week rank and distribution simulator."""

    def simulate(
        self,
        rosters: Mapping[str, Sequence[Any]],
        config: Any,
    ) -> Any:
        ...
