"""
visualizations.py
-----------------
All Plotly chart factory functions for the Fatigue-Efficiency Frontier app.

Design principles:
• Every function returns a go.Figure — fully self-contained, ready for
  st.plotly_chart().
• Dark-navy theme (#0d1117) with accent palette inspired by sports analytics
  dashboards (Opta / StatsBomb).
• No Streamlit imports here — pure visualisation layer.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots

from src.modeling import ModelBundle, RegressionResult, LoessResult

# ── Colour palette ────────────────────────────────────────────────────────────
PALETTE = {
    "background":  "#0d1117",
    "surface":     "#161b22",
    "border":      "#30363d",
    "text":        "#e6edf3",
    "muted":       "#8b949e",
    "accent_blue": "#58a6ff",
    "accent_teal": "#39d353",
    "accent_red":  "#f85149",
    "accent_gold": "#e3b341",
    "accent_purple":"#bc8cff",
    "gradient_low": "#1f6feb",
    "gradient_high":"#f85149",
}

BAND_COLORS: dict[str, str] = {
    "Low":      "#39d353",
    "Moderate": "#e3b341",
    "High":     "#f0883e",
    "Critical": "#f85149",
}

EFFICIENCY_BAND_COLORS: dict[str, str] = {
    "Poor":       "#f85149",
    "Below-Avg":  "#f0883e",
    "Good":       "#e3b341",
    "Elite":      "#39d353",
}


def _base_layout(title: str, xlab: str, ylab: str) -> dict:
    """Return a shared Plotly layout dict (dark theme)."""
    return dict(
        title=dict(text=title, font=dict(size=18, color=PALETTE["text"]), x=0.01),
        xaxis=dict(
            title=xlab,
            gridcolor=PALETTE["border"],
            zeroline=False,
            color=PALETTE["muted"],
        ),
        yaxis=dict(
            title=ylab,
            gridcolor=PALETTE["border"],
            zeroline=False,
            color=PALETTE["muted"],
        ),
        paper_bgcolor=PALETTE["background"],
        plot_bgcolor=PALETTE["surface"],
        font=dict(family="Inter, sans-serif", color=PALETTE["text"]),
        legend=dict(
            bgcolor=PALETTE["surface"],
            bordercolor=PALETTE["border"],
            borderwidth=1,
        ),
        margin=dict(l=60, r=30, t=60, b=60),
    )


# ─────────────────────────────────────────────────────────────────────────────
# 1.  Main Scatter: Fatigue vs Technical Efficiency
# ─────────────────────────────────────────────────────────────────────────────

def scatter_fatigue_vs_efficiency(
    df: pd.DataFrame,
    player: str | None = None,
    bundle: ModelBundle | None = None,
    highlight_outliers: bool = True,
) -> go.Figure:
    """
    Interactive scatter plot of Fatigue_Score (X) vs Technical_Efficiency (Y).
    Coloured by Fatigue_Band; includes OLS and LOESS trend lines.

    If `player` is given, filter to that player's rows only.
    """
    plot_df = df.copy()
    if player:
        plot_df = plot_df[plot_df["player"] == player]

    if plot_df.empty:
        return _empty_figure("No data available for this selection.")

    fig = go.Figure()

    # ── Scatter grouped by Fatigue_Band ─────────────────────────────────────
    if "Fatigue_Band" in plot_df.columns:
        for band, color in BAND_COLORS.items():
            sub = plot_df[plot_df["Fatigue_Band"].astype(str) == band]
            if sub.empty:
                continue
            hover_text = _build_hover(sub)
            fig.add_trace(go.Scatter(
                x=sub["Fatigue_Score"],
                y=sub["Technical_Efficiency"],
                mode="markers",
                name=f"Fatigue: {band}",
                marker=dict(
                    color=color, size=9, opacity=0.82,
                    line=dict(color=PALETTE["border"], width=0.5),
                ),
                text=hover_text,
                hovertemplate="%{text}<extra></extra>",
            ))
    else:
        fig.add_trace(go.Scatter(
            x=plot_df["Fatigue_Score"],
            y=plot_df["Technical_Efficiency"],
            mode="markers",
            marker=dict(color=PALETTE["accent_blue"], size=8, opacity=0.75),
            name="Observations",
        ))

    # ── OLS trend line ───────────────────────────────────────────────────────
    if bundle and bundle.ols:
        ols = bundle.ols
        fig.add_trace(go.Scatter(
            x=ols.fitted_x, y=ols.fitted_y,
            mode="lines",
            name=f"OLS Trend  (R²={ols.r2:.3f})",
            line=dict(color=PALETTE["accent_blue"], width=2, dash="dot"),
        ))

    # ── LOESS smoothed curve ─────────────────────────────────────────────────
    if bundle and bundle.loess:
        loess = bundle.loess
        fig.add_trace(go.Scatter(
            x=loess.x_smooth, y=loess.y_smooth,
            mode="lines",
            name="LOESS Decay Curve",
            line=dict(color=PALETTE["accent_gold"], width=3),
        ))

    # ── Break-point annotation ────────────────────────────────────────────────
    if bundle and bundle.ols and bundle.ols.breakpoint_fatigue is not None:
        bp_f = bundle.ols.breakpoint_fatigue
        bp_te = bundle.ols.breakpoint_te
        fig.add_vline(
            x=bp_f,
            line=dict(color=PALETTE["accent_red"], width=2, dash="dash"),
            annotation_text=f"Break-point @ {bp_f:.2f}",
            annotation_font=dict(color=PALETTE["accent_red"], size=12),
            annotation_position="top right",
        )
        if bp_te is not None:
            fig.add_annotation(
                x=bp_f, y=bp_te,
                text=f"TE = {bp_te:.1f}%",
                showarrow=True,
                arrowhead=2,
                arrowcolor=PALETTE["accent_red"],
                font=dict(color=PALETTE["accent_red"]),
                bgcolor=PALETTE["surface"],
                bordercolor=PALETTE["accent_red"],
            )

    # ── Outlier highlights ────────────────────────────────────────────────────
    if highlight_outliers and bundle and not bundle.outliers.empty:
        outliers = bundle.outliers
        if player:
            outliers = outliers[outliers["player"] == player]
        if not outliers.empty:
            fig.add_trace(go.Scatter(
                x=outliers["Fatigue_Score"],
                y=outliers["Technical_Efficiency"],
                mode="markers",
                name="⚡ Outlier (Elite Under Fatigue)",
                marker=dict(
                    symbol="star", color=PALETTE["accent_purple"],
                    size=16, opacity=1.0,
                    line=dict(color="white", width=1),
                ),
                text=outliers.get("player", pd.Series()).values
                     if "player" in outliers.columns else None,
                hovertemplate="%{text}<extra>Elite-Under-Fatigue Outlier</extra>",
            ))

    layout = _base_layout(
        title=f"Fatigue–Efficiency Frontier  {'· ' + player if player else '(Squad View)'}",
        xlab="Fatigue Score  (DSSH Index)",
        ylab="Technical Efficiency  (%)",
    )
    layout["xaxis"]["range"] = [-0.02, max(0.9, plot_df["Fatigue_Score"].max() * 1.05)]
    layout["yaxis"]["range"] = [
        max(0, plot_df["Technical_Efficiency"].min() - 5),
        min(100, plot_df["Technical_Efficiency"].max() + 5),
    ]
    fig.update_layout(**layout)
    return fig


# ─────────────────────────────────────────────────────────────────────────────
# 2.  Player Timeline: Fatigue & Efficiency over the season
# ─────────────────────────────────────────────────────────────────────────────

def timeline_chart(df: pd.DataFrame, player: str) -> go.Figure:
    """Dual-axis time series: Fatigue_Score and Technical_Efficiency by date."""
    pdata = df[df["player"] == player].sort_values("date")
    if pdata.empty:
        return _empty_figure(f"No data for {player}.")

    fig = make_subplots(specs=[[{"secondary_y": True}]])

    # Fatigue Score (area fill)
    fig.add_trace(go.Scatter(
        x=pdata["date"], y=pdata["Fatigue_Score"],
        mode="lines+markers",
        name="Fatigue Score",
        line=dict(color=PALETTE["accent_red"], width=2),
        marker=dict(size=6),
        fill="tozeroy",
        fillcolor="rgba(248,81,73,0.15)",
    ), secondary_y=False)

    # Technical Efficiency
    fig.add_trace(go.Scatter(
        x=pdata["date"], y=pdata["Technical_Efficiency"],
        mode="lines+markers",
        name="Technical Efficiency (%)",
        line=dict(color=PALETTE["accent_teal"], width=2),
        marker=dict(size=6),
    ), secondary_y=True)

    # Red zone band
    fig.add_hrect(
        y0=0.50, y1=2.0,
        fillcolor="rgba(248,81,73,0.07)",
        line_width=0,
        secondary_y=False,
        annotation_text="Red Zone",
        annotation_font_color=PALETTE["accent_red"],
        annotation_position="top right",
    )

    fig.update_layout(
        **_base_layout(
            title=f"Season Timeline — {player}",
            xlab="Date",
            ylab="Fatigue Score",
        )
    )
    fig.update_yaxes(title_text="Technical Efficiency (%)", secondary_y=True,
                     color=PALETTE["accent_teal"],
                     gridcolor=PALETTE["border"])
    return fig


# ─────────────────────────────────────────────────────────────────────────────
# 3.  Recovery Recommendation Heatmap
# ─────────────────────────────────────────────────────────────────────────────

def rotation_heatmap(red_zone_df: pd.DataFrame) -> go.Figure:
    """
    Colour-coded bar chart showing Red-Zone players ranked by Fatigue Score,
    styled as a rotation-priority dashboard.
    """
    if red_zone_df.empty:
        return _empty_figure("No players currently in the Red Zone. ✅")

    df = red_zone_df.head(20).copy()
    df = df.sort_values("Fatigue_Score")
    colors = [
        PALETTE["accent_red"] if f >= 0.70
        else PALETTE["accent_gold"] if f >= 0.50
        else PALETTE["accent_teal"]
        for f in df["Fatigue_Score"]
    ]

    fig = go.Figure(go.Bar(
        x=df["Fatigue_Score"],
        y=df["player"],
        orientation="h",
        marker_color=colors,
        text=[f"{v:.3f}" for v in df["Fatigue_Score"]],
        textposition="outside",
        hovertemplate=(
            "<b>%{y}</b><br>"
            "Fatigue Score: %{x:.3f}<br>"
            "<extra></extra>"
        ),
    ))
    fig.update_layout(
        **_base_layout(
            title="🔴 Rotation Priority — Red-Zone Players",
            xlab="Fatigue Score (DSSH Index)",
            ylab="",
        )
    )
    fig.update_layout(height=max(350, len(df) * 30))
    fig.add_vline(x=0.50, line=dict(color=PALETTE["accent_red"], dash="dash"),
                  annotation_text="Red Zone Threshold",
                  annotation_font_color=PALETTE["accent_red"])
    return fig


# ─────────────────────────────────────────────────────────────────────────────
# 4.  Outlier Leaderboard
# ─────────────────────────────────────────────────────────────────────────────

def outlier_leaderboard(summary_df: pd.DataFrame) -> go.Figure:
    """
    Horizontal bar chart of 'Genetic Freaks': players ranked by
    average TE above the LOESS-expected curve.
    """
    if summary_df.empty:
        return _empty_figure("Not enough data to compute outliers.")

    fig = go.Figure(go.Bar(
        x=summary_df["Avg_TE_Above_Expected"],
        y=summary_df["player"],
        orientation="h",
        marker=dict(
            color=summary_df["Avg_TE_Above_Expected"],
            colorscale=[[0, PALETTE["accent_blue"]], [1, PALETTE["accent_purple"]]],
            showscale=False,
        ),
        text=[f"+{v:.1f}%" for v in summary_df["Avg_TE_Above_Expected"]],
        textposition="outside",
        hovertemplate=(
            "<b>%{y}</b><br>"
            "Avg TE above expected: %{x:.2f}%<br>"
            "<extra></extra>"
        ),
    ))
    fig.update_layout(
        **_base_layout(
            title="⚡ Genetic Freaks — Elite Efficiency Under Fatigue",
            xlab="Avg Technical Efficiency Above LOESS Expectation (%)",
            ylab="",
        )
    )
    fig.update_layout(height=max(350, len(summary_df) * 32))
    return fig


# ─────────────────────────────────────────────────────────────────────────────
# 5.  Distribution: Fatigue Band Breakdown
# ─────────────────────────────────────────────────────────────────────────────

def fatigue_band_donut(df: pd.DataFrame, team: str | None = None) -> go.Figure:
    """Donut chart showing proportion of player-matches in each Fatigue_Band."""
    plot_df = df.copy()
    if team and "squad" in plot_df.columns:
        plot_df = plot_df[plot_df["squad"] == team]

    if "Fatigue_Band" not in plot_df.columns or plot_df.empty:
        return _empty_figure("Fatigue band data unavailable.")

    counts = (
        plot_df["Fatigue_Band"].astype(str).value_counts()
        .reindex(["Low", "Moderate", "High", "Critical"], fill_value=0)
    )

    fig = go.Figure(go.Pie(
        labels=counts.index,
        values=counts.values,
        hole=0.55,
        marker_colors=[BAND_COLORS[b] for b in counts.index],
        textinfo="percent+label",
        hovertemplate="<b>%{label}</b><br>Matches: %{value}<br>%{percent}<extra></extra>",
    ))
    title_suffix = f" — {team}" if team else " (All Teams)"
    fig.update_layout(
        title=dict(
            text=f"Fatigue Band Distribution{title_suffix}",
            font=dict(size=16, color=PALETTE["text"]),
            x=0.01,
        ),
        paper_bgcolor=PALETTE["background"],
        plot_bgcolor=PALETTE["surface"],
        font=dict(color=PALETTE["text"]),
        showlegend=False,
        margin=dict(l=20, r=20, t=50, b=20),
    )
    return fig


# ─────────────────────────────────────────────────────────────────────────────
# 6.  Minutes Per Matchweek (load management view)
# ─────────────────────────────────────────────────────────────────────────────

def minutes_bar(df: pd.DataFrame, player: str) -> go.Figure:
    """Bar chart of minutes played by match date, colour-coded by Fatigue_Band."""
    pdata = df[df["player"] == player].sort_values("date")
    if pdata.empty:
        return _empty_figure(f"No minutes data for {player}.")

    band_col = pdata.get("Fatigue_Band", pd.Series(["—"] * len(pdata)))
    colors = [
        BAND_COLORS.get(str(b), PALETTE["accent_blue"])
        for b in pdata["Fatigue_Band"].astype(str)
    ] if "Fatigue_Band" in pdata.columns else [PALETTE["accent_blue"]] * len(pdata)

    fig = go.Figure(go.Bar(
        x=pdata["date"],
        y=pdata["minutes"],
        marker_color=colors,
        name="Minutes Played",
        hovertemplate="<b>%{x|%d %b %Y}</b><br>Minutes: %{y}<extra></extra>",
    ))
    fig.add_hline(
        y=90, line=dict(color=PALETTE["muted"], dash="dot"),
        annotation_text="90 min", annotation_font_color=PALETTE["muted"],
    )
    fig.update_layout(
        **_base_layout(
            title=f"Minutes Played Per Match — {player}",
            xlab="Match Date",
            ylab="Minutes",
        )
    )
    return fig


# ─────────────────────────────────────────────────────────────────────────────
# Utility
# ─────────────────────────────────────────────────────────────────────────────

def _build_hover(df: pd.DataFrame) -> list[str]:
    lines = []
    for _, row in df.iterrows():
        parts = []
        if "player" in row:
            parts.append(f"<b>{row['player']}</b>")
        if "date" in row and pd.notna(row["date"]):
            parts.append(f"Date: {pd.Timestamp(row['date']).strftime('%d %b %Y')}")
        if "opponent" in row and pd.notna(row.get("opponent")):
            parts.append(f"vs {row['opponent']}")
        if "minutes" in row:
            parts.append(f"Minutes: {int(row['minutes'])}")
        if "Fatigue_Score" in row:
            parts.append(f"Fatigue: {row['Fatigue_Score']:.3f}")
        if "Technical_Efficiency" in row:
            parts.append(f"TE: {row['Technical_Efficiency']:.1f}%")
        if "Days_Rest" in row:
            parts.append(f"Rest: {int(row['Days_Rest'])}d")
        lines.append("<br>".join(parts))
    return lines


def _empty_figure(message: str) -> go.Figure:
    fig = go.Figure()
    fig.add_annotation(
        x=0.5, y=0.5,
        text=message,
        showarrow=False,
        font=dict(size=16, color=PALETTE["muted"]),
        xref="paper", yref="paper",
    )
    fig.update_layout(
        paper_bgcolor=PALETTE["background"],
        plot_bgcolor=PALETTE["surface"],
        xaxis=dict(visible=False),
        yaxis=dict(visible=False),
        margin=dict(l=20, r=20, t=40, b=20),
    )
    return fig
