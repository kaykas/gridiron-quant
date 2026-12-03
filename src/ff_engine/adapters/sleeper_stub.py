"""Read-only Sleeper public projections ProjectionProvider adapter stub.

Defines the typed contract for public keyless Sleeper NFL stat projections
without performing implicit network I/O from core math modules.
"""
from __future__ import annotations

from typing import Optional

from ..interfaces import LeagueSnapshot


class SleeperProviderStub:
    """Parameterized read-only Sleeper projections adapter template."""

    provider_name = "sleeper"

    def __init__(
        self,
        *,
        base_url: str = "https://api.sleeper.com/projections/nfl",
        timeout_s: int = 20,
    ):
        self.base_url = base_url.rstrip("/")
        self.timeout_s = timeout_s

    def build_projections_url(self, *, season: int, week: int) -> str:
        return f"{self.base_url}/{season}/{week}?season_type=regular"

    def fetch_snapshot(
        self,
        *,
        season: int,
        week: int,
        league_id: Optional[str] = None,
    ) -> LeagueSnapshot:
        raise NotImplementedError(
            "SleeperProviderStub is an offline interface stub. Supply a custom HTTP "
            "implementation or use SyntheticLeagueProvider for offline execution."
        )
