"""
mock_data.py
------------
Generates realistic synthetic player match-log data for demo / offline mode.

Used when:
  • FBRef is rate-limited or unreachable
  • The user wants an instant preview without waiting for scraping
  • Running in a CI / test environment

Data is seeded for reproducibility and calibrated to real-world
Bundesliga / Premier League distributions (2024-25 season averages).
"""

from __future__ import annotations

import random
from datetime import date, timedelta

import numpy as np
import pandas as pd

# ── Team rosters (abbreviated) ────────────────────────────────────────────────
EPL_TEAMS: dict[str, list[str]] = {
    "Arsenal": [
        "Bukayo Saka", "Martin Ødegaard", "Declan Rice", "Gabriel Martinelli",
        "Kai Havertz", "Thomas Partey", "Ben White", "William Saliba",
        "David Raya", "Leandro Trossard", "Jorginho",
    ],
    "Manchester City": [
        "Erling Haaland", "Kevin De Bruyne", "Phil Foden", "Bernardo Silva",
        "Rodri", "Kyle Walker", "Rúben Dias", "Manuel Akanji",
        "Ederson", "Jack Grealish", "İlkay Gündoğan",
    ],
    "Liverpool": [
        "Mohamed Salah", "Virgil van Dijk", "Trent Alexander-Arnold",
        "Alisson", "Dominik Szoboszlai", "Cody Gakpo", "Luis Díaz",
        "Darwin Núñez", "Alexis Mac Allister", "Ryan Gravenberch", "Andy Robertson",
    ],
    "Chelsea": [
        "Cole Palmer", "Moisés Caicedo", "Enzo Fernández", "Nicolas Jackson",
        "Raheem Sterling", "Reece James", "Thiago Silva", "Robert Sánchez",
        "Christopher Nkunku", "Ben Chilwell", "Noni Madueke",
    ],
    "Tottenham": [
        "Son Heung-min", "James Maddison", "Richarlison", "Brennan Johnson",
        "Cristian Romero", "Micky van de Ven", "Guglielmo Vicario",
        "Dejan Kulusevski", "Pedro Porro", "Yves Bissouma", "Destiny Udogie",
    ],
}

BUNDESLIGA_TEAMS: dict[str, list[str]] = {
    "Bayern Munich": [
        "Harry Kane", "Jamal Musiala", "Leroy Sané", "Serge Gnabry",
        "Joshua Kimmich", "Leon Goretzka", "Dayot Upamecano", "Kim Min-jae",
        "Manuel Neuer", "Thomas Müller", "Alphonso Davies",
    ],
    "Bayer Leverkusen": [
        "Florian Wirtz", "Granit Xhaka", "Victor Boniface", "Jonas Hofmann",
        "Alejandro Grimaldo", "Jonathan Tah", "Lukáš Hrádecký",
        "Exequiel Palacios", "Piero Hincapié", "Amine Adli", "Robert Andrich",
    ],
    "Borussia Dortmund": [
        "Karim Adeyemi", "Marco Reus", "Julian Brandt", "Niclas Füllkrug",
        "Emre Can", "Mats Hummels", "Gregor Kobel", "Felix Nmecha",
        "Salih Özcan", "Marcel Sabitzer", "Ian Maatsen",
    ],
    "RB Leipzig": [
        "Lois Openda", "Dani Olmo", "Xavi Simons", "Benjamin Sesko",
        "Kevin Kampl", "Willi Orbán", "Peter Gulácsi", "Castello Lukeba",
        "Christoph Baumgartner", "Yussuf Poulsen", "Mohamed Simakan",
    ],
    "Eintracht Frankfurt": [
        "Omar Marmoush", "Mario Götze", "Hugo Larsson", "Junior Dina Ebimbe",
        "Kevin Trapp", "Tuta", "Robin Koch", "Ellyes Skhiri",
        "Aurelio Buta", "Ansgar Knauff", "Arthur Theate",
    ],
}

ALL_TEAMS: dict[str, dict[str, list[str]]] = {
    "Premier League": EPL_TEAMS,
    "Bundesliga": BUNDESLIGA_TEAMS,
}

# ── Statistical distributions (calibrated to real data) ──────────────────────
# Pass completion % by position archetype
PASS_COMP_DIST = {
    "default": (82, 8),   # (mean, std)
    "Goalkeeper": (90, 5),
    "Defender": (87, 6),
    "Midfielder": (84, 7),
    "Forward": (77, 10),
}

DRIBBLE_DIST = {
    "default": (52, 20),  # dribble success %
}

# Season start
SEASON_START = date(2024, 8, 17)
SEASON_END   = date(2025, 5, 18)


def _classify_position(player: str) -> str:
    """Heuristic position classification from name patterns / known players."""
    keepers = {"Raya", "Ederson", "Alisson", "Neuer", "Hrádecký", "Kobel",
               "Gulácsi", "Sánchez", "Vicario", "Trapp"}
    defenders = {"White", "Saliba", "Walker", "Días", "Akanji", "Alexander-Arnold",
                 "Robertson", "James", "Chilwell", "Romero", "van de Ven",
                 "Upamecano", "Min-jae", "Hummels", "Tah", "Hincapié",
                 "Orbán", "Lukeba", "Koch", "Tuta", "Buta", "Theate",
                 "Porro", "Udogie", "Davies", "Grimaldo"}
    for k in keepers:
        if k.lower() in player.lower():
            return "Goalkeeper"
    for d in defenders:
        if d.lower() in player.lower():
            return "Defender"
    # Rough: if last name suggests a classic midfielder
    mids = {"Rice", "Partey", "Jorginho", "Rodri", "Gündoğan", "Szoboszlai",
            "Mac Allister", "Gravenberch", "Caicedo", "Fernández", "Maddison",
            "Bissouma", "Kimmich", "Goretzka", "Xhaka", "Palacios", "Can",
            "Brandt", "Kampl", "Openda", "Götze", "Larsson", "Skhiri",
            "Ødegaard", "De Bruyne", "Silva", "Andrich"}
    for m in mids:
        if m.lower() in player.lower():
            return "Midfielder"
    return "Forward"


def _match_dates(rng: np.random.Generator, n_matches: int = 40) -> list[date]:
    """
    Generate a realistic EPL/Bundesliga fixture schedule.

    Real teams play ~50 matches over ~38 weeks ≈ one match every 5-6 days.
    We model this as:
      • Normal matchweeks : 4–6 day gaps  (league fixture)
      • Congestion blocks : 4 runs of 3 matches at 2–3 day gaps
                           (double/triple gameweeks, cup + league run)

    This ensures Rolling_7D_Minutes is non-zero for the vast majority of
    appearances, producing meaningful Fatigue_Score variation.
    """
    dates: list[date] = []
    current = SEASON_START

    # Every ~9th match triggers a congestion run of 3 back-to-back fixtures
    congestion_starts = {4, 13, 22, 31}

    i = 0
    while i < n_matches:
        if i in congestion_starts and (i + 2) < n_matches:
            # Three rapid-fire matches: 2–3 day gaps each
            for gap in [int(rng.integers(2, 4)),
                        int(rng.integers(2, 4)),
                        int(rng.integers(2, 4))]:
                current += timedelta(days=gap)
                if current > SEASON_END:
                    return dates
                dates.append(current)
            i += 3
        else:
            # Normal league matchweek: 4–6 day gap
            current += timedelta(days=int(rng.integers(4, 7)))
            if current > SEASON_END:
                break
            dates.append(current)
            i += 1

    return dates


def generate_mock_data(
    league: str,
    seed: int = 42,
) -> pd.DataFrame:
    """
    Generate a synthetic player match-log DataFrame that mimics FBRef structure.

    Parameters
    ----------
    league : str
        "Premier League" or "Bundesliga"
    seed : int
        Random seed for reproducibility.

    Returns
    -------
    pd.DataFrame  with columns:
        player, squad, date, opponent, minutes,
        passes_completed, passes_attempted,
        dribbles_completed, dribbles_attempted,
        progressive_carries, tackles, interceptions, clearances
    """
    rng = np.random.default_rng(seed)
    random.seed(seed)

    teams = ALL_TEAMS.get(league, EPL_TEAMS)
    team_names = list(teams.keys())
    rows = []

    for team, players in teams.items():
        opponents = [t for t in team_names if t != team]
        match_dates = _match_dates(rng, n_matches=34)

        for player in players:
            position = _classify_position(player)
            pass_mean, pass_std = PASS_COMP_DIST.get(position, PASS_COMP_DIST["default"])
            drib_mean, drib_std = DRIBBLE_DIST["default"]

            # "Star" players get a fatigue-resistance bonus
            is_star = rng.random() < 0.25

            for i, match_date in enumerate(match_dates):
                # Rotation: ~20% chance a key player is benched/subbed
                if rng.random() < 0.18:
                    minutes = int(rng.integers(1, 60))
                else:
                    minutes = int(rng.integers(60, 95))

                # Fatigue simulation: later in congested periods → lower stats
                congestion_penalty = 0
                if i > 0:
                    days_since_last = (match_date - match_dates[i - 1]).days
                    if days_since_last <= 4:
                        congestion_penalty = rng.uniform(3, 12)
                    elif days_since_last <= 6:
                        congestion_penalty = rng.uniform(0, 5)

                if is_star:
                    congestion_penalty *= 0.4  # stars resist fatigue

                # Pass stats
                pass_att = int(rng.integers(20, 90))
                eff_pass_pct = max(40, min(98, rng.normal(pass_mean - congestion_penalty, pass_std)))
                pass_comp = int(round(pass_att * eff_pass_pct / 100))

                # Dribble stats
                drib_att = int(rng.integers(0, 8))
                eff_drib_pct = max(0, min(100, rng.normal(drib_mean - congestion_penalty * 0.5, drib_std)))
                drib_comp = int(round(drib_att * eff_drib_pct / 100))

                # Progressive carries
                prog_carries = int(rng.integers(0, 12))

                # Defensive stats (more for defenders/midfielders)
                tackle_base = 4 if position in ("Defender", "Midfielder") else 1
                tackles       = int(rng.integers(0, tackle_base + 4))
                interceptions = int(rng.integers(0, tackle_base + 2))
                clearances    = int(rng.integers(0, tackle_base + 3))

                opponent = random.choice(opponents)
                rows.append({
                    "player":              player,
                    "squad":               team,
                    "position":            position,
                    "date":                pd.Timestamp(match_date),
                    "opponent":            opponent,
                    "minutes":             minutes,
                    "passes_completed":    pass_comp,
                    "passes_attempted":    pass_att,
                    "dribbles_completed":  drib_comp,
                    "dribbles_attempted":  drib_att,
                    "progressive_carries": prog_carries,
                    "tackles":             tackles,
                    "interceptions":       interceptions,
                    "clearances":          clearances,
                })

    df = pd.DataFrame(rows)
    df = df.sort_values(["player", "date"]).reset_index(drop=True)
    return df
