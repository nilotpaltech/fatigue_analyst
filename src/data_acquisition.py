"""
data_acquisition.py
-------------------
Direct FBRef scraping via BeautifulSoup + requests.Session.

Why not pandas.read_html for roster building?
─────────────────────────────────────────────
FBRef tables use multi-level and repeated headers that cause pandas to either
mis-label or drop the 'player' column depending on the page variant. We bypass
this entirely: BeautifulSoup reads the `data-stat` attribute on every <td>
directly, giving perfectly reliable column names regardless of header structure.

Architecture
────────────
1. GET the squad passing-stats page (one request, ~30 players).
   ↳ BS4 pulls player name, player_id, squad, position from <tbody> hrefs.
2. For each player GET passing + possession match-log pages (2 requests each).
   ↳ BS4 reads the `matchlogs_all` table row by row via data-stat attributes.
3. Merge all logs into one tidy DataFrame and Parquet-cache it.

Rate limiting:  4 s base sleep + 0–2 s jitter → ~12–15 req/min (< FBRef's 20).
Caching:        Parquet in /cache — subsequent loads are instant.
"""

from __future__ import annotations

import io
import logging
import random
import re
import time
from pathlib import Path
from typing import Optional

import pandas as pd
import requests
from bs4 import BeautifulSoup

log = logging.getLogger(__name__)

# ── Paths ─────────────────────────────────────────────────────────────────────
CACHE_DIR = Path(__file__).resolve().parent.parent / "cache"
CACHE_DIR.mkdir(parents=True, exist_ok=True)

# ── League config ─────────────────────────────────────────────────────────────
LEAGUE_CONFIG: dict[str, dict] = {
    "Premier League": {"fbref_id": "9",  "url_slug": "Premier-League"},
    "Bundesliga":     {"fbref_id": "20", "url_slug": "Bundesliga"},
}

# ── HTTP ──────────────────────────────────────────────────────────────────────
_UA = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) "
    "Chrome/124.0.0.0 Safari/537.36"
)
_HEADERS = {
    "User-Agent":      _UA,
    "Accept":          "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    "Accept-Language": "en-US,en;q=0.9",
    "Accept-Encoding": "gzip, deflate, br",
    "Referer":         "https://fbref.com/en/comps/",
    "DNT":             "1",
    "Connection":      "keep-alive",
}
_BASE_SLEEP = 4.0
_JITTER     = 2.0


def _sleep() -> None:
    time.sleep(_BASE_SLEEP + random.uniform(0, _JITTER))


def _make_session() -> requests.Session:
    s = requests.Session()
    s.headers.update(_HEADERS)
    return s


# ── Cache ─────────────────────────────────────────────────────────────────────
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


# ── URL builders ──────────────────────────────────────────────────────────────
def _squad_url(league: str, season: str) -> str:
    cfg = LEAGUE_CONFIG[league]
    return (
        f"https://fbref.com/en/comps/{cfg['fbref_id']}/{season}/passing/"
        f"{season}-{cfg['url_slug']}-Stats"
    )

def _matchlog_url(player_id: str, season: str, stat: str) -> str:
    return f"https://fbref.com/en/players/{player_id}/matchlogs/{season}/{stat}/"


# ── HTTP fetch helper ─────────────────────────────────────────────────────────
def _get(session: requests.Session, url: str) -> Optional[requests.Response]:
    try:
        log.info("  GET %s", url)
        r = session.get(url, timeout=25)
        r.raise_for_status()
        _sleep()
        return r
    except requests.RequestException as exc:
        log.warning("  ✗ %s → %s", url, exc)
        return None


# ─────────────────────────────────────────────────────────────────────────────
# Step 1: Squad roster  (BeautifulSoup, data-stat attributes)
# ─────────────────────────────────────────────────────────────────────────────

def _parse_roster(html: str) -> pd.DataFrame:
    """
    Parse a FBRef squad passing-stats page with BS4.
    Uses `data-stat` attributes so multi-level headers are irrelevant.
    Returns columns: player, player_id, squad, position.
    """
    soup = BeautifulSoup(html, "lxml")

    # FBRef's squad stats table has id="stats_passing" or similar
    table = (
        soup.find("table", {"id": re.compile(r"stats_passing")})
        or soup.find("table", {"id": re.compile(r"stats_standard")})
        or soup.find("table", class_=re.compile(r"stats_table"))
    )

    if table is None:
        # Last resort: first table with a tbody and player hrefs
        for t in soup.find_all("table"):
            if t.find("a", href=re.compile(r"/en/players/")):
                table = t
                break

    if table is None:
        log.warning("  No squad table found in HTML")
        return pd.DataFrame()

    rows = []
    tbody = table.find("tbody")
    if tbody is None:
        log.warning("  No <tbody> in squad table")
        return pd.DataFrame()

    for tr in tbody.find_all("tr"):
        # Skip repeated header rows FBRef inserts
        if tr.get("class") and "thead" in tr.get("class"):
            continue

        # Player name + ID from the <a> href
        a = tr.find("a", href=re.compile(r"/en/players/[a-f0-9]"))
        if not a:
            continue
        m = re.search(r"/en/players/([a-f0-9]+)/", a["href"])
        if not m:
            continue

        player_id = m.group(1)
        player    = a.get_text(strip=True)

        # Squad
        td_squad = tr.find("td", {"data-stat": re.compile(r"team|squad")})
        squad = td_squad.get_text(strip=True) if td_squad else ""

        # Position
        td_pos = tr.find("td", {"data-stat": re.compile(r"position|pos")})
        position = td_pos.get_text(strip=True) if td_pos else ""

        rows.append({
            "player":    player,
            "player_id": player_id,
            "squad":     squad,
            "position":  position,
        })

    df = pd.DataFrame(rows).drop_duplicates("player").reset_index(drop=True)
    log.info("  Roster parsed: %d players", len(df))
    return df


# ─────────────────────────────────────────────────────────────────────────────
# Step 2: Per-player match log  (BeautifulSoup, data-stat attributes)
# ─────────────────────────────────────────────────────────────────────────────

# Map FBRef data-stat values → our canonical column names
_STAT_MAP = {
    # identity
    "date":                    "date",
    "comp":                    "competition",
    "round":                   "round",
    "venue":                   "venue",
    "result":                  "result",
    "team":                    "squad",
    "opponent":                "opponent",
    "opp":                     "opponent",
    "game_started":            "started",
    "minutes":                 "minutes",
    "min":                     "minutes",
    # passing
    "passes_completed":        "passes_completed",
    "passes":                  "passes_attempted",
    "passes_pct":              "pass_pct",
    # possession
    "dribbles_completed":      "dribbles_completed",
    "dribbles":                "dribbles_attempted",
    "progressive_carries":     "progressive_carries",
    "carries_progressive_distance": "prog_carry_dist",
    # defense
    "tackles":                 "tackles",
    "interceptions":           "interceptions",
    "clearances":              "clearances",
}


def _parse_matchlog(html: str, player: str, squad: str, stat_type: str) -> Optional[pd.DataFrame]:
    """
    Parse a FBRef per-player match log page with BS4.
    Reads every <td data-stat="..."> so header structure doesn't matter.
    """
    soup = BeautifulSoup(html, "lxml")

    # FBRef match log table has id="matchlogs_all"
    table = (
        soup.find("table", {"id": "matchlogs_all"})
        or soup.find("table", id=re.compile(r"matchlog"))
        or soup.find("table", class_=re.compile(r"stats_table"))
    )
    if table is None:
        log.debug("  No matchlog table for %s/%s", player, stat_type)
        return None

    tbody = table.find("tbody")
    if tbody is None:
        return None

    rows = []
    for tr in tbody.find_all("tr"):
        if tr.get("class") and "thead" in tr.get("class"):
            continue

        row: dict = {"player": player, "squad": squad}
        for td in tr.find_all(["td", "th"]):
            stat = td.get("data-stat", "")
            canon = _STAT_MAP.get(stat)
            if canon:
                row[canon] = td.get_text(strip=True)

        # Must have a usable date
        if "date" not in row or not row["date"]:
            continue
        rows.append(row)

    if not rows:
        return None

    df = pd.DataFrame(rows)
    return _normalise(df)


def _normalise(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    if "date" in df.columns:
        df["date"] = pd.to_datetime(df["date"], errors="coerce")
        df = df.dropna(subset=["date"])
    if "minutes" in df.columns:
        df["minutes"] = pd.to_numeric(df["minutes"], errors="coerce")
        df = df[df["minutes"].fillna(0) > 0].copy()
    for col in ["passes_completed","passes_attempted","dribbles_completed",
                "dribbles_attempted","progressive_carries","tackles",
                "interceptions","clearances"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0)
    return df


# ─────────────────────────────────────────────────────────────────────────────
# Step 3: Merge passing + possession logs
# ─────────────────────────────────────────────────────────────────────────────

def _merge_player_logs(passing: Optional[pd.DataFrame], possession: Optional[pd.DataFrame]) -> Optional[pd.DataFrame]:
    if passing is None and possession is None:
        return None
    if passing is None:
        return possession
    if possession is None:
        return passing

    join_on = [k for k in ["player", "squad", "date"] if k in passing.columns and k in possession.columns]
    extra   = [c for c in possession.columns if c not in passing.columns]
    if extra and join_on:
        return passing.merge(possession[join_on + extra], on=join_on, how="left")
    return passing


# ─────────────────────────────────────────────────────────────────────────────
# Public API
# ─────────────────────────────────────────────────────────────────────────────

def fetch_player_match_logs(
    league_display: str,
    season: str = "2023-24",
    force_refresh: bool = False,
    max_players: int = 40,
) -> pd.DataFrame:
    """
    Scrape FBRef player match logs via BeautifulSoup.

    Returns a tidy DataFrame ready for feature_engineering.engineer_features().
    Raises RuntimeError with a descriptive message on total failure so the
    caller (app.py) can fall back to mock data.
    """
    if league_display not in LEAGUE_CONFIG:
        raise ValueError(f"Unknown league '{league_display}'")

    cache_key = f"fbref__{league_display.replace(' ','_')}__{season}"
    if not force_refresh:
        cached = _load_cache(cache_key)
        if cached is not None:
            return cached

    session = _make_session()

    # ── 1. Roster ─────────────────────────────────────────────────────────────
    r = _get(session, _squad_url(league_display, season))
    if r is None:
        raise RuntimeError(
            f"Could not connect to FBRef ({league_display} {season}). "
            "Check your internet connection or try again in a few minutes."
        )

    roster = _parse_roster(r.text)
    if roster.empty:
        raise RuntimeError(
            "FBRef returned a page but no player data could be parsed. "
            "FBRef may have changed their HTML structure, or Cloudflare "
            "returned a challenge page instead of stats. "
            "Try again in 10–15 minutes or use Demo Mode."
        )

    roster = roster.head(max_players)
    log.info("Scraping match logs for %d players …", len(roster))

    # ── 2. Match logs ─────────────────────────────────────────────────────────
    all_frames: list[pd.DataFrame] = []
    for i, row in roster.iterrows():
        pid, pname, squad = row["player_id"], row["player"], row.get("squad","")
        log.info("  [%d/%d] %s", i+1, len(roster), pname)

        logs = {}
        for stat in ("passing", "possession"):
            resp = _get(session, _matchlog_url(pid, season, stat))
            if resp is not None:
                parsed = _parse_matchlog(resp.text, pname, squad, stat)
                if parsed is not None:
                    logs[stat] = parsed

        merged = _merge_player_logs(logs.get("passing"), logs.get("possession"))
        if merged is not None and not merged.empty:
            all_frames.append(merged)

    if not all_frames:
        raise RuntimeError(
            "No match-log data could be retrieved from FBRef. "
            "FBRef is likely blocking automated requests right now. "
            "Please use Demo Mode or try again in 15 minutes."
        )

    result = pd.concat(all_frames, ignore_index=True)
    result = result.sort_values(["player", "date"]).reset_index(drop=True)
    _save_cache(result, cache_key)
    log.info("Done — %d player-match rows cached.", len(result))
    return result


# ── Helpers for app.py ────────────────────────────────────────────────────────
def get_available_teams(df: pd.DataFrame) -> list[str]:
    if "squad" not in df.columns:
        return []
    return sorted(df["squad"].dropna().unique().tolist())

def get_players_for_team(df: pd.DataFrame, team: str) -> list[str]:
    if "squad" not in df.columns or "player" not in df.columns:
        return []
    return sorted(df.loc[df["squad"] == team, "player"].dropna().unique().tolist())
