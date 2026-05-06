"""
app.py
──────
The Fatigue-Efficiency Frontier
Bundesliga & EPL Physical Load Analytics Platform

Run with:
    streamlit run app.py
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

# ── Path setup ────────────────────────────────────────────────────────────────
ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.feature_engineering import (
    engineer_features,
    get_red_zone_players,
    summarise_player,
    RED_ZONE_THRESHOLD,
)
from src.mock_data import generate_mock_data, ALL_TEAMS
from src.modeling import run_full_model, top_outlier_players
from src.visualizations import (
    scatter_fatigue_vs_efficiency,
    timeline_chart,
    rotation_heatmap,
    outlier_leaderboard,
    fatigue_band_donut,
    minutes_bar,
    PALETTE,
)

logging.basicConfig(level=logging.INFO)
log = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# Pure-Python cell-colour helpers  (no matplotlib required)
# ─────────────────────────────────────────────────────────────────────────────

def _lerp_color(
    value: float,
    vmin: float,
    vmax: float,
    low_rgb: tuple,
    high_rgb: tuple,
    text_dark: str = "#0d1117",
    text_light: str = "#e6edf3",
) -> str:
    """Interpolate between two RGB colours and return a CSS background string."""
    t = max(0.0, min(1.0, (value - vmin) / (vmax - vmin) if vmax != vmin else 0.0))
    r = int(low_rgb[0] + t * (high_rgb[0] - low_rgb[0]))
    g = int(low_rgb[1] + t * (high_rgb[1] - low_rgb[1]))
    b = int(low_rgb[2] + t * (high_rgb[2] - low_rgb[2]))
    lum = 0.299 * r + 0.587 * g + 0.114 * b
    fg  = text_dark if lum > 140 else text_light
    return f"background-color: rgb({r},{g},{b}); color: {fg}"


def _safe_float(v) -> float | None:
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def _style_fatigue(series: pd.Series, vmin: float = 0, vmax: float = 0.8) -> list:
    """RdYlGn_r: green (low fatigue) → yellow → red (high fatigue)."""
    GREEN  = (57, 211, 83)
    YELLOW = (227, 179, 65)
    RED    = (248, 81, 73)
    mid    = vmin + (vmax - vmin) / 2
    out = []
    for v in series:
        fv = _safe_float(v)
        if fv is None:
            out.append("")
            continue
        if fv <= mid:
            out.append(_lerp_color(fv, vmin, mid, GREEN, YELLOW))
        else:
            out.append(_lerp_color(fv, mid, vmax, YELLOW, RED))
    return out


def _style_efficiency(series: pd.Series, vmin: float = 50, vmax: float = 95) -> list:
    """RdYlGn: red (low eff) → yellow → green (high eff)."""
    RED    = (248, 81, 73)
    YELLOW = (227, 179, 65)
    GREEN  = (57, 211, 83)
    mid    = vmin + (vmax - vmin) / 2
    out = []
    for v in series:
        fv = _safe_float(v)
        if fv is None:
            out.append("")
            continue
        if fv <= mid:
            out.append(_lerp_color(fv, vmin, mid, RED, YELLOW))
        else:
            out.append(_lerp_color(fv, mid, vmax, YELLOW, GREEN))
    return out


def _style_reds(series: pd.Series, vmin: float = 0.4, vmax: float = 1.0) -> list:
    """Dark → red for the rotation-priority table."""
    DARK = (33, 38, 45)
    RED  = (248, 81, 73)
    return [
        _lerp_color(fv, vmin, vmax, DARK, RED)
        if (fv := _safe_float(v)) is not None else ""
        for v in series
    ]


def _style_purples(series: pd.Series, vmin: float = 0, vmax: float = 20) -> list:
    """Dark → purple for the outlier leaderboard."""
    DARK   = (33, 38, 45)
    PURPLE = (188, 140, 255)
    return [
        _lerp_color(fv, vmin, vmax, DARK, PURPLE)
        if (fv := _safe_float(v)) is not None else ""
        for v in series
    ]

# ─────────────────────────────────────────────────────────────────────────────
# Page config
# ─────────────────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="The Fatigue-Efficiency Frontier",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
/* ── Global ── */
html, body, [class*="css"] {
    font-family: 'Inter', 'Segoe UI', sans-serif;
}
[data-testid="stAppViewContainer"] {
    background-color: #0d1117;
    color: #e6edf3;
}
[data-testid="stSidebar"] {
    background-color: #161b22;
    border-right: 1px solid #30363d;
}
[data-testid="stSidebar"] * {
    color: #e6edf3 !important;
}

/* ── Metric cards ── */
[data-testid="stMetric"] {
    background-color: #161b22;
    border: 1px solid #30363d;
    border-radius: 10px;
    padding: 14px 18px;
}
[data-testid="stMetricLabel"] { color: #8b949e !important; font-size: 0.78rem; }
[data-testid="stMetricValue"] { color: #e6edf3 !important; font-size: 1.5rem; }
[data-testid="stMetricDelta"] { font-size: 0.8rem; }

/* ── Tab bar ── */
.stTabs [data-baseweb="tab-list"] {
    background-color: #161b22;
    border-radius: 8px;
    padding: 4px;
    gap: 4px;
}
.stTabs [data-baseweb="tab"] {
    color: #8b949e;
    background-color: transparent;
    border-radius: 6px;
    padding: 8px 18px;
    font-size: 0.88rem;
    font-weight: 500;
}
.stTabs [aria-selected="true"] {
    background-color: #21262d !important;
    color: #58a6ff !important;
}

/* ── DataFrames ── */
[data-testid="stDataFrame"] {
    border: 1px solid #30363d;
    border-radius: 8px;
}

/* ── Expanders / Research box ── */
.streamlit-expanderHeader {
    background-color: #161b22 !important;
    color: #e6edf3 !important;
    border: 1px solid #30363d;
    border-radius: 8px;
}
.streamlit-expanderContent {
    background-color: #0d1117;
    border: 1px solid #30363d;
    border-top: none;
    border-radius: 0 0 8px 8px;
}

/* ── Section divider ── */
hr { border-color: #30363d; }

/* ── Alert / info boxes ── */
.stAlert {
    border-radius: 8px;
    border: 1px solid #30363d;
}

/* ── Selectbox, slider ── */
.stSelectbox > div, .stSlider > div {
    background-color: #161b22;
}
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────────────────
# Data loading (cached)
# ─────────────────────────────────────────────────────────────────────────────

@st.cache_data(ttl=3600, show_spinner=False)
def load_data(league: str, api_key: str, use_live: bool) -> tuple[pd.DataFrame, str]:
    """
    Load + feature-engineer data.
    Returns (df, source_label) where source_label describes what was loaded.
    Falls back to mock data on any API error.
    """
    if use_live and api_key:
        try:
            from src.data_acquisition import fetch_player_match_logs
            raw = fetch_player_match_logs(league, api_key=api_key)
            return engineer_features(raw), "live"
        except Exception as exc:
            return engineer_features(generate_mock_data(league)), f"fallback:{exc}"
    return engineer_features(generate_mock_data(league)), "demo"


# ─────────────────────────────────────────────────────────────────────────────
# Sidebar
# ─────────────────────────────────────────────────────────────────────────────

with st.sidebar:
    st.markdown("""
    <div style="padding:12px 0 6px 0;">
      <span style="font-size:1.6rem;">⚡</span>
      <span style="font-size:1.1rem; font-weight:700; color:#58a6ff;">
        Fatigue-Efficiency Frontier
      </span>
    </div>
    <p style="font-size:0.78rem; color:#8b949e; margin-top:0;">
      Bundesliga & EPL Physical Load Analytics
    </p>
    """, unsafe_allow_html=True)

    st.divider()

    # ── Data source ───────────────────────────────────────────────────────────
    st.markdown("**Data Source**")
    use_live_data = st.toggle(
        "Use Live Data  (API-Football)",
        value=False,
        help=(
            "Uses API-Football — a free REST API that provides real player "
            "match stats (passes, dribbles, tackles, minutes) per fixture.\n\n"
            "Free tier: 100 requests/day. A full league season uses ~381 "
            "requests total, spread across 4 days. After that, all data is "
            "served from the local cache for free.\n\n"
            "Get a free key at: dashboard.api-football.com"
        ),
    )

    api_key = ""
    if use_live_data:
        st.markdown(
            "**API Key** — [Get free key ↗](https://dashboard.api-football.com)",
            unsafe_allow_html=False,
        )
        api_key = st.text_input(
            "Paste your API-Football key",
            type="password",
            placeholder="xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx",
            help="Register free at dashboard.api-football.com → copy your key",
        )

        if api_key:
            from src.data_acquisition import validate_api_key
            with st.spinner("Validating key …"):
                valid, msg = validate_api_key(api_key)
            if valid:
                st.success(msg)
            else:
                st.error(f"❌ {msg}")
                api_key = ""   # block live load on bad key
        else:
            st.info(
                "Enter your API key above to load real match data.\n\n"
                "**Demo mode** is active until you paste a key.",
                icon="🔑",
            )
    else:
        st.success("🔵 **Demo mode** — synthetic 2024/25 season data.", icon="✅")

    st.divider()

    # ── League / Team / Player selectors ─────────────────────────────────────
    st.markdown("**Filters**")

    league = st.selectbox(
        "League",
        options=["Premier League", "Bundesliga"],
        index=0,
    )

    # Load data (spinner while waiting)
    with st.spinner("Loading data …"):
        df_full, _data_source = load_data(league, api_key, use_live=use_live_data and bool(api_key))

    # Show fallback warning outside cache so it's always visible
    if _data_source.startswith("fallback:"):
        err_msg = _data_source.replace("fallback:", "").strip()
        st.warning(f"⚠️ Live data unavailable — showing demo data.\n\n_{err_msg}_")

    teams = sorted(df_full["squad"].dropna().unique().tolist())
    selected_team = st.selectbox("Team", options=teams)

    team_df = df_full[df_full["squad"] == selected_team]
    players = sorted(team_df["player"].dropna().unique().tolist())
    selected_player = st.selectbox("Player", options=players)

    st.divider()

    # ── Player summary card ───────────────────────────────────────────────────
    summary = summarise_player(df_full, selected_player)
    if summary:
        st.markdown("**Player Summary**")
        fatigue_val = summary.get("Peak Fatigue Score", 0)
        band = summary.get("Peak Fatigue Band", "—")
        band_emoji = {"Low": "🟢", "Moderate": "🟡", "High": "🟠", "Critical": "🔴"}.get(band, "⚪")

        st.markdown(f"""
        <div style="background:#21262d; border:1px solid #30363d; border-radius:10px; padding:14px;">
          <div style="font-size:1rem; font-weight:700; color:#e6edf3; margin-bottom:8px;">
            {selected_player}
          </div>
          <div style="font-size:0.8rem; color:#8b949e;">{summary.get('Squad','')}</div>
          <hr style="border-color:#30363d; margin:8px 0;">
          <table style="width:100%; font-size:0.82rem; color:#e6edf3;">
            <tr><td style="color:#8b949e;">Matches</td>
                <td style="text-align:right;">{summary['Matches Analysed']}</td></tr>
            <tr><td style="color:#8b949e;">Avg Minutes</td>
                <td style="text-align:right;">{summary['Avg Minutes / Match']}'</td></tr>
            <tr><td style="color:#8b949e;">Avg Pass %</td>
                <td style="text-align:right;">{summary['Avg Pass %']}%</td></tr>
            <tr><td style="color:#8b949e;">Avg Dribble %</td>
                <td style="text-align:right;">{summary['Avg Dribble %']}%</td></tr>
            <tr><td style="color:#8b949e;">Avg Tech Eff.</td>
                <td style="text-align:right;">{summary['Avg Technical Eff.']}%</td></tr>
            <tr><td style="color:#8b949e;">Peak Fatigue</td>
                <td style="text-align:right; font-weight:700; color:#f85149;">
                    {fatigue_val:.3f}</td></tr>
            <tr><td style="color:#8b949e;">Peak Band</td>
                <td style="text-align:right;">{band_emoji} {band}</td></tr>
            <tr><td style="color:#8b949e;">Rest @ Peak</td>
                <td style="text-align:right;">{summary['Days Rest (Peak)']}d</td></tr>
          </table>
        </div>
        """, unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────────────────
# Main panel header
# ─────────────────────────────────────────────────────────────────────────────

st.markdown(f"""
<h1 style="color:#e6edf3; font-size:1.8rem; margin-bottom:0;">
  ⚡ The Fatigue-Efficiency Frontier
</h1>
<p style="color:#8b949e; font-size:0.95rem; margin-top:4px;">
  {league} · {selected_team} · {selected_player}
</p>
""", unsafe_allow_html=True)

st.divider()

# ── Top KPI metrics row ───────────────────────────────────────────────────────
player_df = df_full[df_full["player"] == selected_player].copy()
team_red_zone = get_red_zone_players(df_full, team=selected_team)
n_red_zone = len(
    df_full[df_full["squad"] == selected_team]
    .sort_values("date").groupby("player").last()
    .query(f"Fatigue_Score >= {RED_ZONE_THRESHOLD}")
)
avg_te = round(player_df["Technical_Efficiency"].mean(), 1) if not player_df.empty else 0
peak_fatigue = (
    float(player_df["Fatigue_Score"].max())
    if not player_df.empty else 0.0
)
total_minutes = int(player_df["minutes"].sum()) if not player_df.empty else 0

col1, col2, col3, col4, col5 = st.columns(5)
col1.metric("Avg Technical Efficiency", f"{avg_te}%",
            delta=f"{avg_te - 75:.1f}% vs 75% baseline")
col2.metric("Peak Fatigue Score", f"{peak_fatigue:.3f}",
            delta="🔴 Red Zone" if peak_fatigue >= RED_ZONE_THRESHOLD else "✅ OK",
            delta_color="inverse")
col3.metric("Total Minutes (Season)", f"{total_minutes:,}'")
col4.metric(f"Red-Zone Players · {selected_team}", n_red_zone,
            delta="rotation needed" if n_red_zone > 2 else "squad OK",
            delta_color="inverse")
col5.metric("Matches Analysed", len(player_df))

st.divider()

# ─────────────────────────────────────────────────────────────────────────────
# Run model for current selection
# ─────────────────────────────────────────────────────────────────────────────
with st.spinner("Running models …"):
    player_bundle = run_full_model(player_df)
    squad_bundle  = run_full_model(df_full[df_full["squad"] == selected_team])
    outlier_summary = top_outlier_players(squad_bundle.outliers, n=10)

# ─────────────────────────────────────────────────────────────────────────────
# Tab layout
# ─────────────────────────────────────────────────────────────────────────────
tab_scatter, tab_timeline, tab_squad, tab_rotation, tab_outliers, tab_research = st.tabs([
    "📊 Fatigue Frontier",
    "📈 Season Timeline",
    "🏟️ Squad View",
    "🔄 Rotation Advisor",
    "⚡ Genetic Freaks",
    "🔬 Research Notes",
])


# ══════════════════════════════════════════════════════════════════════════════
# TAB 1 · Fatigue Frontier (main scatter)
# ══════════════════════════════════════════════════════════════════════════════
with tab_scatter:
    st.subheader("Fatigue–Efficiency Scatter")
    st.caption(
        "Each point = one match appearance. Colour = Fatigue Band. "
        "Gold curve = LOESS decay. Blue dashed = OLS trend. "
        "Red line = estimated break-point."
    )

    view_mode = st.radio(
        "View", ["Player", "Full Squad"], horizontal=True, key="scatter_view"
    )

    if view_mode == "Player":
        fig = scatter_fatigue_vs_efficiency(player_df, player=selected_player, bundle=player_bundle)
    else:
        squad_df = df_full[df_full["squad"] == selected_team]
        fig = scatter_fatigue_vs_efficiency(squad_df, bundle=squad_bundle)

    st.plotly_chart(fig, use_container_width=True, key="tab1_scatter")

    # Model stats
    if player_bundle.is_sufficient and player_bundle.ols:
        ols = player_bundle.ols
        bp  = ols.breakpoint_fatigue
        mc1, mc2, mc3, mc4 = st.columns(4)
        mc1.metric("OLS Slope", f"{ols.slope:+.3f}",
                   help="Efficiency change per 1-unit increase in Fatigue Score")
        mc2.metric("OLS Intercept", f"{ols.intercept:.2f}%",
                   help="Predicted efficiency at Fatigue = 0")
        mc3.metric("R²", f"{ols.r2:.4f}",
                   help="Proportion of variance explained by fatigue")
        mc4.metric("Break-Point (Fatigue)", f"{bp:.3f}" if bp else "Not reached",
                   help=f"Fatigue Score where efficiency drops >10%")
    else:
        st.info(
            f"⚠️ Only {player_bundle.n_observations} observations for {selected_player}. "
            f"Need ≥ 8 for regression."
        )

    st.markdown("---")
    col_bar, col_donut = st.columns([2, 1])
    with col_bar:
        st.plotly_chart(minutes_bar(player_df, selected_player), use_container_width=True, key="tab1_minutes_bar")
    with col_donut:
        squad_df = df_full[df_full["squad"] == selected_team]
        st.plotly_chart(fatigue_band_donut(squad_df, team=selected_team), use_container_width=True, key="tab1_donut")


# ══════════════════════════════════════════════════════════════════════════════
# TAB 2 · Season Timeline
# ══════════════════════════════════════════════════════════════════════════════
with tab_timeline:
    st.subheader(f"Season Timeline — {selected_player}")
    st.caption(
        "Dual-axis chart: Red area = Fatigue Score (left axis). "
        "Teal line = Technical Efficiency % (right axis). "
        "Shaded band = Red Zone (Fatigue ≥ 0.5)."
    )
    st.plotly_chart(timeline_chart(player_df, selected_player), use_container_width=True, key="tab2_timeline")

    # Raw data table (collapsible)
    with st.expander("📋 Raw match-log data"):
        display_cols = [
            c for c in [
                "date", "opponent", "minutes", "Days_Rest",
                "Rolling_7D_Minutes", "Fatigue_Score",
                "Pass_Pct", "Dribble_Pct", "Technical_Efficiency",
                "Fatigue_Band", "Efficiency_Band",
            ]
            if c in player_df.columns
        ]
        st.dataframe(
            player_df[display_cols]
            .sort_values("date", ascending=False)
            .style.format({
                "Fatigue_Score": "{:.3f}",
                "Pass_Pct": "{:.1f}",
                "Dribble_Pct": "{:.1f}",
                "Technical_Efficiency": "{:.1f}",
                "Rolling_7D_Minutes": "{:.0f}",
                "Days_Rest": "{:.0f}",
            })
            .apply(_style_fatigue,    subset=["Fatigue_Score"],        axis=0)
            .apply(_style_efficiency, subset=["Technical_Efficiency"], axis=0),
            use_container_width=True,
            height=420,
        )


# ══════════════════════════════════════════════════════════════════════════════
# TAB 3 · Squad View
# ══════════════════════════════════════════════════════════════════════════════
with tab_squad:
    st.subheader(f"{selected_team} — Squad-Level Fatigue Overview")

    squad_full = df_full[df_full["squad"] == selected_team]

    # Latest fatigue per player
    latest_per_player = (
        squad_full.sort_values("date")
        .groupby("player", as_index=False)
        .last()[[
            "player", "date", "minutes", "Days_Rest",
            "Fatigue_Score", "Technical_Efficiency", "Fatigue_Band",
        ]]
        .sort_values("Fatigue_Score", ascending=False)
    )

    st.markdown("**Current Fatigue Snapshot (Last Match per Player)**")
    st.dataframe(
        latest_per_player.style.format({
            "Fatigue_Score": "{:.3f}",
            "Technical_Efficiency": "{:.1f}",
            "Days_Rest": "{:.0f}",
        })
        .apply(_style_fatigue,    subset=["Fatigue_Score"],        axis=0)
        .apply(_style_efficiency, subset=["Technical_Efficiency"], axis=0),
        use_container_width=True,
        height=420,
    )

    st.divider()
    st.subheader("Squad Frontier (All Players)")
    st.caption(
        "All player-match observations for the selected team. "
        "Stars = outliers maintaining elite efficiency under load."
    )
    st.plotly_chart(
        scatter_fatigue_vs_efficiency(squad_full, bundle=squad_bundle, highlight_outliers=True),
        use_container_width=True,
        key="tab3_squad_scatter",
    )


# ══════════════════════════════════════════════════════════════════════════════
# TAB 4 · Rotation Advisor
# ══════════════════════════════════════════════════════════════════════════════
with tab_rotation:
    st.subheader("🔄 Recovery & Rotation Recommendation")
    st.caption(
        f"Players with a Fatigue Score ≥ **{RED_ZONE_THRESHOLD}** are flagged for rest "
        "based on the DSSH formula (rolling 7-day minutes × inverse rest days)."
    )

    # Filter scope
    scope = st.radio("Scope", ["Selected Team", "Entire League"], horizontal=True, key="rot_scope")
    if scope == "Selected Team":
        rz_df = get_red_zone_players(df_full, team=selected_team)
    else:
        rz_df = get_red_zone_players(df_full)

    if rz_df.empty:
        st.success("✅ No players currently in the Red Zone. All rotations look healthy.")
    else:
        st.error(
            f"⚠️ **{len(rz_df)} player(s)** flagged for rotation. "
            "Consider resting or substituting these players."
        )

        # Heatmap bar
        st.plotly_chart(rotation_heatmap(rz_df), use_container_width=True, key="tab4_rotation_heatmap")

        # Table — hide the internal is_gk bool column
        st.markdown("**Full Red-Zone Table**")
        display_rz = rz_df.drop(columns=["is_gk"], errors="ignore")
        show_cols = [c for c in [
            "player", "squad", "position", "Rotation_Priority", "date", "minutes",
            "Days_Rest", "Rolling_7D_Minutes", "Fatigue_Score",
            "Technical_Efficiency", "Fatigue_Band",
        ] if c in display_rz.columns]

        st.dataframe(
            display_rz[show_cols]
            .style.format({
                "Fatigue_Score": "{:.3f}",
                "Technical_Efficiency": "{:.1f}",
                "Rolling_7D_Minutes": "{:.0f}",
                "Days_Rest": "{:.0f}",
            })
            .apply(_style_reds, subset=["Fatigue_Score"], axis=0),
            use_container_width=True,
        )

        # Priority messaging
        st.markdown("---")
        st.markdown("### 📋 Rotation Priorities")

        # Separate outfield from GK
        outfield_rz = rz_df[~rz_df.get("is_gk", pd.Series(False, index=rz_df.index))]
        gk_rz       = rz_df[rz_df.get("is_gk", pd.Series(False, index=rz_df.index))]

        for _, row in outfield_rz.head(5).iterrows():
            fatigue = row["Fatigue_Score"]
            rest    = int(row.get("Days_Rest", 0))
            te      = row.get("Technical_Efficiency", 0)
            priority = row.get("Rotation_Priority", "")
            recommendation = (
                "Full rest recommended — bench for next fixture."
                if fatigue >= 0.60
                else "Sub off at 60–70 min or rotate from starting XI."
                if fatigue >= 0.40
                else "Monitor closely; limit to 75 min if possible."
            )
            st.markdown(
                f"**{row['player']}** &nbsp;|&nbsp; {priority} &nbsp;|&nbsp; "
                f"Fatigue: `{fatigue:.3f}` &nbsp;|&nbsp; Rest: `{rest}d` &nbsp;|&nbsp; "
                f"TE: `{te:.1f}%`  \n→ _{recommendation}_"
            )

        if not gk_rz.empty:
            st.markdown("---")
            st.info(
                "🧤 **Goalkeeper note:** Goalkeepers are flagged at a higher fatigue "
                f"threshold (×{1.5:.1f}× outfield). Their lower sprint volume and "
                "eccentric load means high-minute totals are less injurious. "
                "Rotation is advisory, not urgent.",
                icon="ℹ️",
            )
            for _, row in gk_rz.iterrows():
                fatigue = row["Fatigue_Score"]
                rest    = int(row.get("Days_Rest", 0))
                st.markdown(
                    f"🧤 **{row['player']}** &nbsp;|&nbsp; 🟡 Monitor (GK) &nbsp;|&nbsp; "
                    f"Fatigue: `{fatigue:.3f}` &nbsp;|&nbsp; Rest: `{rest}d`  \n"
                    "→ _Standard rotation timing; no urgent action needed._"
                )


# ══════════════════════════════════════════════════════════════════════════════
# TAB 5 · Genetic Freaks (Outliers)
# ══════════════════════════════════════════════════════════════════════════════
with tab_outliers:
    st.subheader("⚡ Genetic Freaks — Elite Efficiency Under Fatigue")
    st.caption(
        "Players whose Technical Efficiency consistently *exceeds* the LOESS-predicted "
        "value at their fatigue level. These outliers demonstrate exceptional physical "
        "resilience — high training load tolerance, superior recovery capacity, or "
        "elite neuromuscular efficiency."
    )

    scope_o = st.radio("Scope", ["Selected Team", "Entire League"], horizontal=True, key="out_scope")
    if scope_o == "Selected Team":
        analysis_df = df_full[df_full["squad"] == selected_team]
    else:
        analysis_df = df_full.copy()

    outlier_bundle = run_full_model(analysis_df)
    outlier_sum    = top_outlier_players(outlier_bundle.outliers, n=15)

    if outlier_sum.empty:
        st.info("Not enough data to compute outliers. Try switching to 'Entire League' scope.")
    else:
        st.plotly_chart(outlier_leaderboard(outlier_sum), use_container_width=True, key="tab5_outlier_chart")

        st.markdown("**Outlier Leaderboard**")
        st.dataframe(
            outlier_sum.style.format({
                "Avg_TE_Above_Expected": "{:.2f}%",
                "Avg_Fatigue_Score": "{:.3f}",
                "Avg_Technical_Efficiency": "{:.1f}%",
            })
            .apply(_style_purples, subset=["Avg_TE_Above_Expected"], axis=0),
            use_container_width=True,
        )

        st.markdown("---")
        st.markdown("""
        **How outlier status is determined:**
        - The LOESS curve estimates *expected* Technical Efficiency at each fatigue level.
        - `TE_Above_Expected = Observed TE − LOESS Predicted TE`
        - A player is an outlier if their `TE_Above_Expected` exceeds the 75th percentile
          + 1.0 × IQR **and** they are genuinely fatigued (Fatigue Score ≥ 0.35).
        - Players appear here across multiple matches — repeated outlier status
          indicates a structural trait, not a lucky game.
        """)


# ══════════════════════════════════════════════════════════════════════════════
# TAB 6 · Research Notes
# ══════════════════════════════════════════════════════════════════════════════
with tab_research:
    st.subheader("🔬 Research Notes: The Physiology of Football Fatigue")
    st.caption("Evidence-based context for interpreting the Fatigue-Efficiency model.")
    st.divider()

    with st.expander("📖 1 · Physiological Basis of Fatigue in High-Intensity Intermittent Sports", expanded=True):
        st.markdown("""
        Football is classified as a **high-intensity intermittent sport** — players perform
        repeated bouts of near-maximal effort separated by short recovery intervals
        (Bangsbo et al., 2006). Elite outfield players cover **10–13 km per 90 minutes**,
        with up to **1,200 direction changes** and **200+ high-intensity actions**.

        ### The Two Fatigue Windows
        | Window | Onset | Mechanism | Recovery |
        |--------|-------|-----------|----------|
        | **Acute** | Within match (~60–75 min) | Phosphocreatine depletion, muscle glycogen reduction, K⁺ accumulation | 48–72 hours |
        | **Residual** | 24–72 hours post-match | Eccentric-induced micro-trauma (EIMD), inflammatory cascade, CNS fatigue | 48–96 hours |

        ### Key Biochemical Mechanisms
        - **Phosphocreatine (PCr) depletion**: PCr stores (~22 mmol/kg DM) are exhausted within
          5–8 seconds of maximal sprint effort. Re-synthesis requires ~8 minutes of active
          rest — far exceeding in-play recovery periods during congested fixtures.
        - **Glycogen depletion**: Type II fast-twitch fibres, responsible for explosive
          actions, can deplete local glycogen stores by >80% in a single 90-minute match
          (Krustrup et al., 2011). Resynthesis requires 24–48 hours and adequate CHO intake.
        - **Central nervous system (CNS) fatigue**: Repeated maximal efforts decrease
          voluntary activation of motor units — explaining the "mental heaviness" reported
          by players in congested schedules even when peripheral biomarkers appear normal.

        > 💡 **Key Insight**: Research shows that **technical performance** (pass completion,
        > dribble success) begins degrading 15–20% when residual fatigue is not fully resolved
        > between matches — even when physical output metrics (distance, sprint count)
        > appear only moderately reduced (Mohr et al., 2003).
        """)

    with st.expander("⚗️ 2 · The DSSH Fatigue Index — Formula & Rationale"):
        st.markdown(r"""
        ### The DSSH Formula

        $$\text{Fatigue\_Score} = \frac{\text{Rolling\_7D\_Minutes}}{180} \times \frac{1}{\text{Days\_Rest} + 1}$$

        **Component breakdown:**

        | Term | Description | Rationale |
        |------|-------------|-----------|
        | `Rolling_7D_Minutes` | Total minutes played in the 7 days prior to this match | Captures **cumulative load** within a physiologically relevant window |
        | `÷ 180` | Normalises to the theoretical maximum (2 × 90 min in one week) | Yields a 0–1+ scale; values >1 indicate triple-match congestion |
        | `1 / (Days_Rest + 1)` | Inverse of recovery days | Penalises short turnarounds: 1 rest day = 0.5, 3 days = 0.25, 7 days = 0.125 |

        ### Interpretation
        | Score | Band | Physiological State |
        |-------|------|---------------------|
        | 0.00 – 0.20 | 🟢 Low | Fully recovered; optimal technical output expected |
        | 0.20 – 0.40 | 🟡 Moderate | Minor residual fatigue; <5% efficiency loss typical |
        | 0.40 – 0.60 | 🟠 High | Elevated EIMD; 5–10% efficiency drop; rotation advised |
        | 0.60 + | 🔴 Critical | Severe congestion; >10% efficiency drop; rest mandatory |

        ### Limitations & Extensions
        The current index treats all minutes equally. Future extensions could weight by
        **match intensity** (via pressing intensity metrics), **travel distance**, or
        **ambient temperature** — all known fatigue modulators (Dupont et al., 2010).
        """)

    with st.expander("📐 3 · Statistical Methods: OLS vs LOESS"):
        st.markdown("""
        ### Ordinary Least Squares (OLS)
        We fit **TE = β₀ + β₁ × Fatigue_Score** as a simple linear baseline.

        - **Advantage**: Interpretable slope (efficiency loss per fatigue unit) and
          clean break-point derivation.
        - **Limitation**: Assumes a linear relationship — likely an over-simplification.
          Real fatigue-performance curves are typically **J-shaped** or **sigmoidal**.

        ### LOESS (Locally Weighted Scatterplot Smoothing)
        A non-parametric estimator that fits a local polynomial to a moving window of
        data. Controlled by the `frac` bandwidth parameter (0.35 used here):

        - **Lower frac**: Wiggly curve, captures local structure, risk of overfitting.
        - **Higher frac**: Smooth global trend, loses local nuance.

        LOESS is preferred for **break-point visualisation** since it reveals the true
        inflection point without imposing a linear assumption.

        ### Outlier Detection
        Players above the **75th percentile + 1.0 × IQR** of `(TE − LOESS_Expected)`
        at fatigue levels ≥ 0.35 are classified as "Genetic Freaks" — a term borrowed
        from sports science literature referring to athletes with atypically high
        training load tolerance (Buchheit & Simpson, 2017).
        """)

    with st.expander("📚 4 · References"):
        st.markdown("""
        1. **Bangsbo, J., Mohr, M., & Krustrup, P.** (2006). Physical and metabolic demands
           of training and match-play in the elite football player.
           *Journal of Sports Sciences*, 24(7), 665–674.

        2. **Buchheit, M., & Simpson, B.M.** (2017). Player-tracking technology:
           Half-time score and second-half opportunities.
           *International Journal of Sports Physiology and Performance*, 12(S2), S2-2-S2-7.

        3. **Dupont, G., Nedelec, M., McCall, A., McCormack, D., Berthoin, S., & Wisløff, U.**
           (2010). Effect of 2 soccer matches in a week on physical performance and injury rate.
           *The American Journal of Sports Medicine*, 38(9), 1752–1758.

        4. **Krustrup, P., Ørtenblad, N., Nielsen, J., Nybo, L., Gunnarsson, T.P.,
           Iaia, F.M., ... & Bangsbo, J.** (2011). Maximal voluntary contraction force,
           SR function and glycogen resynthesis during the first 72 h after a high-level
           competitive soccer game. *European Journal of Applied Physiology*, 111(12), 2987–2995.

        5. **Mohr, M., Krustrup, P., & Bangsbo, J.** (2003). Match performance of high-standard
           soccer players with special reference to development of fatigue.
           *Journal of Sports Sciences*, 21(7), 519–528.

        6. **Nedelec, M., McCall, A., Carling, C., Legall, F., Berthoin, S., & Dupont, G.**
           (2014). The influence of soccer playing actions on the recovery kinetics after a
           soccer match. *Journal of Strength and Conditioning Research*, 28(6), 1517–1523.
        """)


# ── Footer ────────────────────────────────────────────────────────────────────
st.divider()
st.markdown("""
<p style="text-align:center; color:#8b949e; font-size:0.78rem; padding:8px 0;">
  ⚡ Fatigue-Efficiency Frontier &nbsp;·&nbsp;
  Data: API-Football (live) / synthetic demo (offline) &nbsp;·&nbsp;
  Built with Streamlit · Plotly · scikit-learn · statsmodels
</p>
""", unsafe_allow_html=True)
