"""
feature_engineering.py
-----------------------
Computes the "DSSH" fatigue metrics and technical-efficiency composite for
every player-match observation.

Fatigue_Score formula (DSSH):
    Fatigue_Score = (Rolling_7D_Minutes / 180) × (1 / (Days_Rest + 1))

    180 ≈ maximum conceivable minutes a player could accumulate in 7 days
          (e.g. 90 min × 2 matches = 180).  Values above 1.0 are possible
          for triple-week schedules.

Technical_Efficiency:
    TE = (Pass% + Dribble%) / 2
    where Pass%    = passes_completed / passes_attempted × 100
          Dribble% = dribbles_completed / dribbles_attempted × 100

Red-Zone threshold:
    A Fatigue_Score ≥ RED_ZONE_THRESHOLD flags a player for rotation advice.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

# ── Constants ─────────────────────────────────────────────────────────────────
MAX_7D_MINUTES: float = 180.0           # normalisation denominator
RED_ZONE_THRESHOLD: float = 0.20        # fatigue score above which = "Red Zone"
HIGH_EFFICIENCY_THRESHOLD: float = 75.0 # TE ≥ this → "Elite" performance band


# ─────────────────────────────────────────────────────────────────────────────
# Core feature-engineering pipeline
# ─────────────────────────────────────────────────────────────────────────────

def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Full feature-engineering pipeline.

    Expects a DataFrame with at least:
        player, date, minutes,
        passes_completed, passes (attempted),
        dribbles_completed, dribbles (attempted)

    Returns the same DataFrame with additional columns:
        Days_Rest, Rolling_7D_Minutes, Fatigue_Score,
        Pass_Pct, Dribble_Pct, Technical_Efficiency,
        Fatigue_Band, Efficiency_Band
    """
    df = df.copy()
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df = df.dropna(subset=["player", "date"])
    df = df.sort_values(["player", "date"]).reset_index(drop=True)

    # ── Per-player rolling computations ──────────────────────────────────────
    # Iterate explicitly to avoid pandas groupby consuming 'player' into index
    processed_parts = []
    for player_name, group in df.groupby("player", sort=False):
        part = _per_player_features(group.copy())
        part["player"] = player_name          # guarantee the column is present
        processed_parts.append(part)
    df = pd.concat(processed_parts, ignore_index=True)

    # ── Technical-efficiency composite ───────────────────────────────────────
    df = _compute_efficiency(df)

    # ── Categorical bands for heatmap / colouring ─────────────────────────
    df["Fatigue_Band"] = pd.cut(
        df["Fatigue_Score"],
        bins=[-np.inf, 0.20, 0.40, 0.60, np.inf],
        labels=["Low", "Moderate", "High", "Critical"],
    )

    df["Efficiency_Band"] = pd.cut(
        df["Technical_Efficiency"],
        bins=[-np.inf, 50, 65, 80, np.inf],
        labels=["Poor", "Below-Avg", "Good", "Elite"],
    )

    # ── Days since last match (global) ────────────────────────────────────
    # (already computed per player; rename for clarity)
    return df.reset_index(drop=True)


def _per_player_features(group: pd.DataFrame) -> pd.DataFrame:
    """Compute rolling and lag features within a single player's history."""
    group = group.sort_values("date").copy()

    # ── Days_Rest: days since previous appearance ─────────────────────────
    group["Days_Rest"] = (
        group["date"].diff().dt.days.fillna(7).clip(lower=1)
    )

    # ── Rolling_7D_Minutes: minutes played in the 7 days BEFORE this match ─
    # Build a cumulative sum indexed by date, then look back 7 calendar days
    # using a simple shift + expanding window on the sorted date array.
    mins = group["minutes"].values
    dates = group["date"].values.astype("datetime64[D]")
    rolling_7d = np.zeros(len(group), dtype=float)

    for i in range(1, len(group)):
        cutoff = dates[i] - np.timedelta64(7, "D")
        mask = (dates[:i] >= cutoff) & (dates[:i] < dates[i])
        rolling_7d[i] = float(mins[:i][mask].sum())

    group["Rolling_7D_Minutes"] = rolling_7d

    # ── Fatigue_Score (DSSH formula) ─────────────────────────────────────
    group["Fatigue_Score"] = (
        (group["Rolling_7D_Minutes"] / MAX_7D_MINUTES)
        * (1.0 / (group["Days_Rest"] + 1.0))
    )

    return group


def _compute_efficiency(df: pd.DataFrame) -> pd.DataFrame:
    """Compute Pass%, Dribble%, and the composite Technical_Efficiency."""
    # ── Identify column names (flexible naming from scraper) ──────────────
    pass_comp_col  = _find_col(df, ["passes_completed", "cmp"])
    pass_att_col   = _find_col(df, ["passes_attempted", "passes", "att"])
    drib_comp_col  = _find_col(df, ["dribbles_completed", "succ"])
    drib_att_col   = _find_col(df, ["dribbles_attempted", "dribbles", "att.1"])

    # ── Pass% ─────────────────────────────────────────────────────────────
    if pass_comp_col and pass_att_col:
        df["Pass_Pct"] = np.where(
            df[pass_att_col] > 0,
            df[pass_comp_col] / df[pass_att_col] * 100,
            np.nan,
        )
    else:
        df["Pass_Pct"] = np.nan

    # ── Dribble% ──────────────────────────────────────────────────────────
    if drib_comp_col and drib_att_col:
        df["Dribble_Pct"] = np.where(
            df[drib_att_col] > 0,
            df[drib_comp_col] / df[drib_att_col] * 100,
            np.nan,
        )
    else:
        df["Dribble_Pct"] = np.nan

    # ── Technical_Efficiency: mean of available metrics ───────────────────
    efficiency_components = [c for c in ["Pass_Pct", "Dribble_Pct"] if c in df.columns]
    if efficiency_components:
        df["Technical_Efficiency"] = df[efficiency_components].mean(axis=1, skipna=True)
    else:
        df["Technical_Efficiency"] = np.nan

    # Clip to [0, 100]
    df["Technical_Efficiency"] = df["Technical_Efficiency"].clip(0, 100)

    return df


def _find_col(df: pd.DataFrame, candidates: list[str]) -> str | None:
    """Return the first candidate column name that exists in df."""
    for c in candidates:
        if c in df.columns:
            return c
    return None


# ─────────────────────────────────────────────────────────────────────────────
# Recovery & rotation helpers
# ─────────────────────────────────────────────────────────────────────────────

def _is_goalkeeper(position_str: str) -> bool:
    """
    Return True if the position string indicates a goalkeeper.
    Handles FBRef formats like 'GK', 'Goalkeeper', 'G', as well as
    the heuristic labels from mock_data.
    """
    if not position_str:
        return False
    p = str(position_str).strip().upper()
    return p in {"GK", "G", "GOALKEEPER", "GOALKEEPERS"} or p.startswith("GK")


# Separate threshold for goalkeepers — they cover far less distance and
# experience lower eccentric load, so a higher fatigue score is tolerable.
GK_RED_ZONE_MULTIPLIER: float = 1.5   # GK threshold = RED_ZONE_THRESHOLD × 1.5


def get_red_zone_players(
    df: pd.DataFrame,
    team: str | None = None,
    lookback_days: int = 60,
) -> pd.DataFrame:
    """
    Return players flagged for rotation, with goalkeeper-aware thresholds.

    Goalkeepers use RED_ZONE_THRESHOLD × GK_RED_ZONE_MULTIPLIER because
    they cover ~half the distance of outfield players and have much lower
    eccentric loading. They are still shown in the rotation table but with
    a "Monitor (GK)" priority label rather than a hard rotation call.
    """
    required_cols = {"player", "Fatigue_Score", "Technical_Efficiency"}
    if not required_cols.issubset(df.columns):
        return pd.DataFrame()

    work = df.copy()
    if team and "squad" in work.columns:
        work = work[work["squad"] == team]

    def _peak_rows(frame: pd.DataFrame) -> pd.DataFrame:
        idx = frame.groupby("player")["Fatigue_Score"].idxmax()
        return frame.loc[idx].copy()

    if "date" in work.columns:
        max_date = work["date"].max()
        cutoff   = max_date - pd.Timedelta(days=lookback_days)
        recent   = work[work["date"] >= cutoff]
        candidate = _peak_rows(recent if not recent.empty else work)
    else:
        candidate = _peak_rows(work)

    pos_col = "position" if "position" in candidate.columns else None
    candidate["is_gk"] = (
        candidate[pos_col].apply(_is_goalkeeper) if pos_col else False
    )

    gk_threshold  = RED_ZONE_THRESHOLD * GK_RED_ZONE_MULTIPLIER
    of_mask = (~candidate["is_gk"]) & (candidate["Fatigue_Score"] >= RED_ZONE_THRESHOLD)
    gk_mask = candidate["is_gk"]  & (candidate["Fatigue_Score"] >= gk_threshold)
    red_zone = candidate[of_mask | gk_mask].copy()

    if red_zone.empty:
        candidate2 = _peak_rows(work)
        candidate2["is_gk"] = (
            candidate2[pos_col].apply(_is_goalkeeper) if pos_col else False
        )
        of2 = (~candidate2["is_gk"]) & (candidate2["Fatigue_Score"] >= RED_ZONE_THRESHOLD)
        gk2 = candidate2["is_gk"] & (candidate2["Fatigue_Score"] >= gk_threshold)
        red_zone = candidate2[of2 | gk2].copy()

    def _priority(row):
        f = row["Fatigue_Score"]
        if row.get("is_gk", False):
            return "🟡 Monitor (GK)"
        if f >= 0.60: return "🔴 Critical"
        if f >= 0.40: return "🟠 High"
        return "🟡 Moderate"

    red_zone["Rotation_Priority"] = red_zone.apply(_priority, axis=1)
    red_zone = red_zone.sort_values(
        ["is_gk", "Fatigue_Score"], ascending=[True, False]
    )

    cols_to_show = [
        c for c in [
            "player", "squad", "position", "date", "minutes",
            "Days_Rest", "Rolling_7D_Minutes",
            "Fatigue_Score", "Technical_Efficiency",
            "Fatigue_Band", "Rotation_Priority", "is_gk",
        ]
        if c in red_zone.columns
    ]
    return red_zone[cols_to_show].reset_index(drop=True)


def summarise_player(df: pd.DataFrame, player: str) -> dict:
    """
    Return a dict of summary statistics for a single player,
    suitable for display in the sidebar info panel.

    Fatigue is reported as the PEAK value in the most recent 30-day window
    (or season peak if no recent data), so the sidebar always reflects the
    player's highest load period rather than an arbitrarily low last-match value.
    """
    pdata = df[df["player"] == player].copy()
    if pdata.empty:
        return {}

    pdata = pdata.sort_values("date")
    latest = pdata.iloc[-1]

    # ── Peak fatigue: last 30 days, falling back to season peak ──────────────
    max_date = pdata["date"].max()
    recent   = pdata[pdata["date"] >= max_date - pd.Timedelta(days=30)]
    if recent.empty or recent["Fatigue_Score"].max() == 0:
        recent = pdata   # fall back to full season

    peak_row    = recent.loc[recent["Fatigue_Score"].idxmax()]
    peak_score  = float(peak_row["Fatigue_Score"])
    peak_band   = str(peak_row.get("Fatigue_Band", "—"))
    peak_rest   = int(peak_row.get("Days_Rest", 0))

    return {
        "Player":                player,
        "Squad":                 latest.get("squad", "—"),
        "Matches Analysed":      len(pdata),
        "Avg Minutes / Match":   round(pdata["minutes"].mean(), 1),
        "Avg Pass %":            round(pdata["Pass_Pct"].mean(), 1)
                                 if "Pass_Pct" in pdata else "—",
        "Avg Dribble %":         round(pdata["Dribble_Pct"].mean(), 1)
                                 if "Dribble_Pct" in pdata else "—",
        "Avg Technical Eff.":    round(pdata["Technical_Efficiency"].mean(), 1),
        "Peak Fatigue Score":    round(peak_score, 3),
        "Peak Fatigue Band":     peak_band,
        "Days Rest (Peak)":      peak_rest,
        "Latest Fatigue Score":  round(float(latest["Fatigue_Score"]), 3),
    }
