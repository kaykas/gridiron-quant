"""Provider adapters (synthetic offline generator and external platform stubs)."""
from __future__ import annotations

from .espn_stub import EspnProviderStub
from .mfl_stub import MflProviderStub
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
    "EspnProviderStub",
    "FICTIONAL_TEAMS",
    "MflProviderStub",
    "SleeperProviderStub",
    "SyntheticLeagueProvider",
    "SyntheticSeasonData",
    "SyntheticWeekData",
    "generate_synthetic_season",
    "generate_synthetic_week",
]
