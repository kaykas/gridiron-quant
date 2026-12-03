"""Read-only ESPN Fantasy ProjectionProvider adapter stub.

Defines the typed contract for ESPN league snapshots without embedding any
league identifiers, owner names, or session cookies.
"""
from __future__ import annotations

import os
from typing import Optional

from ..interfaces import LeagueSnapshot


class EspnProviderStub:
    """Parameterized read-only ESPN adapter template."""

    provider_name = "espn"

    def __init__(
        self,
        *,
        base_url: str = "https://lm-api-reads.fantasy.espn.com/apis/v3/games/ffl",
        auth_token_env: Optional[str] = None,
        timeout_s: int = 20,
    ):
        self.base_url = base_url.rstrip("/")
        self.auth_token_env = auth_token_env
        self.timeout_s = timeout_s

    def _read_auth_token(self) -> Optional[str]:
        if not self.auth_token_env:
            return None
        return os.environ.get(self.auth_token_env)

    def build_league_url(self, *, season: int, league_id: str, view: str = "mRoster") -> str:
        return f"{self.base_url}/seasons/{season}/segments/0/leagues/{league_id}?view={view}"

    def fetch_snapshot(
        self,
        *,
        season: int,
        week: int,
        league_id: Optional[str] = None,
    ) -> LeagueSnapshot:
        raise NotImplementedError(
            "EspnProviderStub is an offline interface stub. Supply a custom HTTP "
            "implementation or use SyntheticLeagueProvider for offline execution."
        )
