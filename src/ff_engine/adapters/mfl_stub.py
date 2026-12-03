"""Read-only MyFantasyLeague (MFL) ProjectionProvider adapter stub.

Provides the typed integration boundary for MFL league exports without embedding
any league identifiers, franchise defaults, or platform credentials.
"""
from __future__ import annotations

import os
from typing import Optional

from ..interfaces import LeagueSnapshot


class MflProviderStub:
    """Parameterized read-only MFL adapter template.

    Subclass or override ``fetch_snapshot`` to connect to MFL's public export
    endpoints (``TYPE=rosters``, ``TYPE=projectedScores``, ``TYPE=nflSchedule``).
    Credentials, if needed for private leagues, should be injected via an explicit
    environment variable name at construction time and never hardcoded.
    """

    provider_name = "mfl"

    def __init__(
        self,
        *,
        host: str = "https://api.myfantasyleague.com",
        auth_header_env: Optional[str] = None,
        timeout_s: int = 20,
    ):
        self.host = host.rstrip("/")
        self.auth_header_env = auth_header_env
        self.timeout_s = timeout_s

    def _read_auth_header(self) -> Optional[str]:
        if not self.auth_header_env:
            return None
        return os.environ.get(self.auth_header_env)

    def build_export_url(self, *, season: int, export_type: str, league_id: Optional[str] = None, week: Optional[int] = None) -> str:
        params = [f"TYPE={export_type}", "JSON=1"]
        if league_id:
            params.append(f"L={league_id}")
        if week is not None:
            params.append(f"W={week}")
        return f"{self.host}/{season}/export?" + "&".join(params)

    def fetch_snapshot(
        self,
        *,
        season: int,
        week: int,
        league_id: Optional[str] = None,
    ) -> LeagueSnapshot:
        raise NotImplementedError(
            "MflProviderStub is an offline interface stub. Supply a custom HTTP "
            "implementation or use SyntheticLeagueProvider for offline execution."
        )
