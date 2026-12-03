"""Vegas betting lines, implied team totals, and game-script adapter.

Normalizes provider team code aliases consistently across implied team total,
opponent implied team total, spread, and situational multiplier lookups, and
returns neutral 1.0 when no line is registered for a given (week, team).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Tuple


@dataclass(frozen=True)
class VegasGameLine:
    week: int
    away_team: str
    home_team: str
    over_under: float
    spread: float  # Negative means home team is favored (e.g. -6.5)

    @property
    def home_implied_total(self) -> float:
        return round((self.over_under / 2.0) - (self.spread / 2.0), 2)

    @property
    def away_implied_total(self) -> float:
        return round((self.over_under / 2.0) + (self.spread / 2.0), 2)


_TEAM_ALIAS_MAP: Dict[str, str] = {
    "KC": "KCC",
    "NE": "NEP",
    "GB": "GBP",
    "NO": "NOS",
    "LV": "LVR",
    "TB": "TBB",
    "SF": "SFO",
    "LA": "LAR",
    "JAX": "JAC",
    "WSH": "WAS",
}


def normalize_team_code(team: str) -> str:
    t = (team or "").strip().upper()
    return _TEAM_ALIAS_MAP.get(t, t)


class VegasOddsAdapter:
    def __init__(self, custom_lines: Optional[Dict[str, VegasGameLine]] = None):
        self.lines: Dict[Tuple[int, str], float] = {}
        self.spreads: Dict[Tuple[int, str], float] = {}
        self._games: Dict[Tuple[int, str, str], VegasGameLine] = {}
        if custom_lines:
            for game in custom_lines.values():
                self.register_game(game)

    @property
    def game_count(self) -> int:
        return len(self._games)

    def register_game(self, game: VegasGameLine) -> None:
        canon_home = normalize_team_code(game.home_team)
        canon_away = normalize_team_code(game.away_team)
        self._games[(game.week, canon_away, canon_home)] = game
        for ht in {game.home_team.strip().upper(), canon_home}:
            self.lines[(game.week, ht)] = game.home_implied_total
            self.spreads[(game.week, ht)] = game.spread
        for at in {game.away_team.strip().upper(), canon_away}:
            self.lines[(game.week, at)] = game.away_implied_total
            self.spreads[(game.week, at)] = -game.spread

    def has_line(self, week: int, team: str) -> bool:
        return (week, normalize_team_code(team)) in self.lines

    def get_spread(self, week: int, team: str) -> Optional[float]:
        nt = normalize_team_code(team)
        if (week, nt) not in self.spreads:
            return None
        return self.spreads[(week, nt)]

    def get_implied_team_total(self, week: int, team: str) -> float:
        return self.lines.get((week, normalize_team_code(team)), 22.0)

    def get_opponent_implied_team_total(self, week: int, team: str) -> float:
        nt = normalize_team_code(team)
        itt = self.get_implied_team_total(week, nt)
        spread = self.spreads.get((week, nt), 0.0)
        return round(itt + spread, 2)

    def get_game_script_multiplier(self, week: int, team: str, position: str) -> float:
        """Compute smooth situational game-script multiplier (1.0 if no line exists)."""
        if not self.has_line(week, team):
            return 1.0

        nt = normalize_team_code(team)
        itt = self.get_implied_team_total(week, nt)
        spread = self.spreads.get((week, nt), 0.0)
        pos = position.upper()

        multiplier = 1.0 + (itt - 22.0) * 0.015
        if pos == "RB":
            multiplier += max(-0.08, min(0.08, -spread * 0.012))
        elif pos in ("WR", "TE"):
            multiplier += max(-0.08, min(0.08, spread * 0.012))
        elif pos == "DEF":
            opp_itt = self.get_opponent_implied_team_total(week, nt)
            multiplier += max(-0.15, min(0.15, (23.0 - opp_itt) * 0.02))

        return max(0.80, min(1.25, round(multiplier, 3)))
