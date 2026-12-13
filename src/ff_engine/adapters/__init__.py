"""Provider adapters (synthetic offline generator, live Sleeper/ESPN importers, and stubs)."""
from __future__ import annotations

from .espn_live import (
    EspnLeagueAnalysis,
    EspnTeamStanding,
    extract_espn_slot_rules,
    fetch_espn_league,
    parse_espn_league_payload,
)
from .espn_stub import EspnProviderStub
from .mfl_stub import MflProviderStub
from .sleeper_live import (
    SleeperLeagueAnalysis,
    SleeperTeamStanding,
    fetch_sleeper_league,
    parse_sleeper_league_payload,
)
from .sleeper_stub import SleeperProviderStub
from .synthetic import (
    FICTIONAL_TEAMS,
    SyntheticLeagueProvider,
    SyntheticSeasonData,
    SyntheticWeekData,
    generate_synthetic_season,
    generate_synthetic_week,
)

__all__ = [
    "EspnLeagueAnalysis",
    "EspnProviderStub",
    "EspnTeamStanding",
    "FICTIONAL_TEAMS",
    "MflProviderStub",
    "SleeperLeagueAnalysis",
    "SleeperProviderStub",
    "SleeperTeamStanding",
    "SyntheticLeagueProvider",
    "SyntheticSeasonData",
    "SyntheticWeekData",
    "extract_espn_slot_rules",
    "fetch_espn_league",
    "fetch_sleeper_league",
    "generate_synthetic_season",
    "generate_synthetic_week",
    "parse_espn_league_payload",
    "parse_sleeper_league_payload",
]
