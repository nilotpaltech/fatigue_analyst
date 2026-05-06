"""
data_acquisition.py
-------------------
Real player match-log data via API-Football (api-sports.io).

Why API-Football instead of FBRef?
────────────────────────────────────
FBRef uses Cloudflare protection that blocks all automated requests
(Python requests, soccerdata, selenium) regardless of headers or delays.
API-Football is a purpose-built sports REST API:
  • Free tier: 100 requests/day — enough for a full league season.
  • No scraping: clean JSON responses, no Cloudflare, no rate-limit bans.
  • Per-fixture player stats include: minutes, passes total, pass accuracy %,
    dribbles attempted, dribbles succeeded, tackles, interceptions.

Registration: https://dashboard.api-football.com  (free, instant)

Data flow
─────────
1. GET /fixtures?league=<id>&season=<year>   → list of all fixture IDs
2. GET /fixtures/players?fixture=<id>         → all player stats for that fixture
3. Merge, cache as Parquet, engineer features.

With caching, the full EPL 2024-25 season (380 fixtures) costs ~381 requests
total, spread across 4 days on the free tier.  Subsequent loads are free.
"""

from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Optional
import re

import pandas as pd
import requests

log = logging.getLogger(__name__)

CACHE_DIR = Path(__file__).resolve().parent.parent / "cache"
CACHE_DIR.mkdir(parents=True, exist_ok=True)

BASE_URL = "https://v3.football.api-sports.io"

# League IDs in API-Football
LEAGUE_IDS = {
    "Premier League": 39,
    "Bundesliga":     78,
}

# Season year (API-Football uses the start year, e.g. 2024 for 2024-25)
DEFAULT_SEASON = 2024


# ─────────────────────────────────────────────────────────────────────────────
# Cache helpers
# ─────────────────────────────────────────────────────────────────────────────

def _cache_path(key: str) -> Path:
    return CACHE_DIR / (re.sub(r"[^\w]", "_", key) + ".parquet")

def _load_cache(key: str) -> Optional[pd.DataFrame]:
    p = _cache_path(key)
    if p.exists():
        log.info("Cache hit: %s", p.name)
        return pd.read_parquet(p)
    return None

def _save_cache(df: pd.DataFrame, key: str) -> None:
    df.to_parquet(_cache_path(key), index=False)
    log.info("Cached %d rows → %s", len(df), _cache_path(key).name)


# ─────────────────────────────────────────────────────────────────────────────
# API client
# ─────────────────────────────────────────────────────────────────────────────

def _get(api_key: str, endpoint: str, params: dict) -> Optional[dict]:
    """Single authenticated GET request to API-Football."""
    headers = {
        "x-apisports-key": api_key,
        "x-rapidapi-key":  api_key,  # works with both hosts
    }
    try:
        r = requests.get(
            f"{BASE_URL}/{endpoint}",
            headers=headers,
            params=params,
            timeout=20,
        )
        r.raise_for_status()
        data = r.json()
        # API-Football wraps errors in the response body
        errors = data.get("errors", {})
        if errors:
            log.warning("API error on %s: %s", endpoint, errors)
            return None
        return data
    except requests.RequestException as exc:
        log.warning("Request failed (%s): %s", endpoint, exc)
        return None


def validate_api_key(api_key: str) -> tuple[bool, str]:
    """
    Test the API key against the /status endpoint.
    Returns (is_valid, message).
    """
    if not api_key or len(api_key.strip()) < 10:
        return False, "API key is too short — check you copied it correctly."

    data = _get(api_key.strip(), "status", {})
    if data is None:
        return False, "Could not connect to API-Football. Check your internet connection."

    account = data.get("response", {}).get("account", {})
    sub     = data.get("response", {}).get("subscription", {})
    req     = data.get("response", {}).get("requests", {})

    if not account:
        # Unauthenticated response still returns 200 but empty account
        errors = data.get("errors", {})
        if errors:
            return False, f"API key rejected: {list(errors.values())[0]}"
        return False, "Unexpected response from API. Try again."

    plan       = sub.get("plan", "Free")
    used_today = req.get("current", 0)
    limit_day  = req.get("limit_day", 100)

    return True, (
        f"✅ Connected — **{plan}** plan · "
        f"**{used_today}/{limit_day}** requests used today"
    )


# ─────────────────────────────────────────────────────────────────────────────
# Fixture list
# ─────────────────────────────────────────────────────────────────────────────

def _fetch_fixture_ids(
    api_key: str,
    league_id: int,
    season: int,
    max_fixtures: int = 60,
) -> list[int]:
    """
    Fetch the list of completed fixture IDs for a league/season.
    Sorted by date ascending.  Capped at max_fixtures to stay within
    the free-tier daily limit.
    """
    cache_key = f"fixtures__{league_id}__{season}"
    cached = _load_cache(cache_key)
    if cached is not None:
        return cached["fixture_id"].tolist()[:max_fixtures]

    data = _get(api_key, "fixtures", {
        "league": league_id,
        "season": season,
        "status": "FT",   # full-time (completed) matches only
    })
    if data is None:
        return []

    fixtures = data.get("response", [])
    rows = []
    for f in fixtures:
        fid  = f["fixture"]["id"]
        date = f["fixture"]["date"][:10]
        home = f["teams"]["home"]["name"]
        away = f["teams"]["away"]["name"]
        rows.append({"fixture_id": fid, "date": date, "home": home, "away": away})

    if not rows:
        return []

    df = pd.DataFrame(rows).sort_values("date")
    _save_cache(df, cache_key)
    return df["fixture_id"].tolist()[:max_fixtures]


# ─────────────────────────────────────────────────────────────────────────────
# Player stats per fixture
# ─────────────────────────────────────────────────────────────────────────────

_STAT_EXTRACTORS = {
    # key in our output → (group, stat_name in API response)
    "minutes":             ("games",    "minutes"),
    "passes_completed":    ("passes",   "total"),
    "pass_pct_raw":        ("passes",   "accuracy"),   # "85%" or 85
    "dribbles_attempted":  ("dribbles", "attempts"),
    "dribbles_completed":  ("dribbles", "success"),
    "tackles":             ("tackles",  "total"),
    "interceptions":       ("tackles",  "interceptions"),
}


def _extract_stat(stats_list: list[dict], group: str, name: str):
    """Navigate the API-Football nested stats structure."""
    for item in stats_list:
        if item.get("type", "").lower() == group.lower():
            return item.get("value")
    # Also try flat structure
    for item in stats_list:
        if item.get("type", "").lower().replace(" ", "_") == name.lower():
            return item.get("value")
    return None


def _parse_fixture_players(
    api_key: str,
    fixture_id: int,
    fixture_date: str,
    league_display: str,
) -> list[dict]:
    """
    Fetch and parse player statistics for a single fixture.
    Returns a list of row dicts.
    """
    data = _get(api_key, "fixtures/players", {"fixture": fixture_id})
    if data is None:
        return []

    rows = []
    for team_block in data.get("response", []):
        team_name = team_block.get("team", {}).get("name", "Unknown")

        for player_block in team_block.get("players", []):
            pinfo = player_block.get("player", {})
            pname = pinfo.get("name", "")
            if not pname:
                continue

            stats = player_block.get("statistics", [{}])[0]

            # Minutes played
            games   = stats.get("games", {})
            minutes = games.get("minutes") or 0
            if not minutes or int(minutes) == 0:
                continue   # DNP / not played

            # Position
            position = games.get("position", "")

            # Passes
            passes      = stats.get("passes", {})
            pass_total  = passes.get("total") or 0
            pass_acc    = passes.get("accuracy")            # may be "85%" or 85 or None
            if isinstance(pass_acc, str):
                pass_acc = pass_acc.replace("%", "").strip()
            try:
                pass_pct = float(pass_acc) if pass_acc is not None else None
            except (ValueError, TypeError):
                pass_pct = None

            # Estimate passes_completed from pct if we have both
            if pass_pct and pass_total:
                passes_completed = int(round(pass_total * pass_pct / 100))
            elif pass_total:
                passes_completed = int(pass_total * 0.83)  # league-avg fallback
            else:
                passes_completed = 0

            # Dribbles
            dribbles = stats.get("dribbles", {})
            drib_att  = dribbles.get("attempts") or 0
            drib_succ = dribbles.get("success")  or 0

            # Tackles / interceptions
            tackles_data  = stats.get("tackles", {})
            tackles       = tackles_data.get("total")        or 0
            interceptions = tackles_data.get("interceptions") or 0

            rows.append({
                "player":              pname,
                "squad":               team_name,
                "position":            position,
                "date":                pd.Timestamp(fixture_date),
                "fixture_id":          fixture_id,
                "minutes":             int(minutes),
                "passes_completed":    int(passes_completed),
                "passes_attempted":    int(pass_total),
                "dribbles_completed":  int(drib_succ),
                "dribbles_attempted":  int(drib_att),
                "tackles":             int(tackles),
                "interceptions":       int(interceptions),
                "progressive_carries": 0,   # not in API-Football free tier
                "clearances":          0,
            })

    return rows


# ─────────────────────────────────────────────────────────────────────────────
# Public API
# ─────────────────────────────────────────────────────────────────────────────

def fetch_player_match_logs(
    league_display: str,
    api_key: str,
    season: int = DEFAULT_SEASON,
    max_fixtures: int = 60,
    force_refresh: bool = False,
) -> pd.DataFrame:
    """
    Fetch player match logs from API-Football.

    Parameters
    ----------
    league_display : "Premier League" or "Bundesliga"
    api_key        : API-Football key from dashboard.api-football.com
    season         : Start year of the season (2024 = 2024-25)
    max_fixtures   : Cap to control daily request usage (default 60)
    force_refresh  : Bypass cache

    Returns
    -------
    pd.DataFrame ready for feature_engineering.engineer_features()

    Raises
    ------
    ValueError  : invalid league name
    RuntimeError: API failure with descriptive message
    """
    if league_display not in LEAGUE_IDS:
        raise ValueError(f"Unknown league '{league_display}'")

    league_id = LEAGUE_IDS[league_display]
    cache_key = f"apifootball__{league_display.replace(' ','_')}__{season}"

    if not force_refresh:
        cached = _load_cache(cache_key)
        if cached is not None:
            return cached

    api_key = api_key.strip()

    # ── 1. Get fixture IDs ────────────────────────────────────────────────────
    log.info("Fetching fixture list: %s %s", league_display, season)
    fixture_ids = _fetch_fixture_ids(api_key, league_id, season, max_fixtures)

    if not fixture_ids:
        raise RuntimeError(
            "No completed fixtures found. Check your API key and season. "
            "The free tier allows 100 requests/day — "
            "if you've hit the limit, try again tomorrow."
        )

    log.info("Found %d fixtures — fetching player stats …", len(fixture_ids))

    # ── 2. Fetch fixture IDs individually (cached per-fixture) ────────────────
    # Cache fixture-level data so we only spend 1 request per fixture ever.
    fixture_cache_key = f"fixtures_list__{league_id}__{season}"
    fixture_df        = _load_cache(fixture_cache_key)

    date_map: dict[int, str] = {}
    if fixture_df is not None and "fixture_id" in fixture_df.columns and "date" in fixture_df.columns:
        date_map = dict(zip(fixture_df["fixture_id"], fixture_df["date"].astype(str)))

    all_rows: list[dict] = []
    for i, fid in enumerate(fixture_ids):
        fix_cache = f"fixture_players__{fid}"
        fix_cached = _load_cache(fix_cache)

        if fix_cached is not None:
            all_rows.extend(fix_cached.to_dict("records"))
            continue

        fdate = date_map.get(fid, "2024-08-17")
        log.info("  [%d/%d] fixture %d", i + 1, len(fixture_ids), fid)
        rows = _parse_fixture_players(api_key, fid, fdate, league_display)

        if rows:
            fix_df = pd.DataFrame(rows)
            _save_cache(fix_df, fix_cache)
            all_rows.extend(rows)

        time.sleep(0.5)   # polite delay — well within free-tier limits

    if not all_rows:
        raise RuntimeError(
            "No player data returned. "
            "You may have hit the 100 request/day free-tier limit. "
            "Try again tomorrow, or use Demo Mode."
        )

    result = pd.DataFrame(all_rows)
    result["date"] = pd.to_datetime(result["date"], errors="coerce")
    result = result.sort_values(["player", "date"]).reset_index(drop=True)

    _save_cache(result, cache_key)
    log.info("Done — %d player-match rows.", len(result))
    return result


# ── Convenience helpers ───────────────────────────────────────────────────────

def get_available_teams(df: pd.DataFrame) -> list[str]:
    if "squad" not in df.columns:
        return []
    return sorted(df["squad"].dropna().unique().tolist())

def get_players_for_team(df: pd.DataFrame, team: str) -> list[str]:
    if "squad" not in df.columns or "player" not in df.columns:
        return []
    return sorted(df.loc[df["squad"] == team, "player"].dropna().unique().tolist())
