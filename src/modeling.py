"""
modeling.py
-----------
Statistical modelling layer for the Fatigue-Efficiency Frontier.

Models implemented
──────────────────
1. OLS Linear Regression  (sklearn)
   – Baseline: fit a line through (Fatigue_Score, Technical_Efficiency).
   – Derive the *breakpoint* Fatigue_Score where the predicted TE first
     drops more than 10 % below the intercept.

2. LOESS / LOWESS Smoothing  (statsmodels)
   – Non-parametric local regression that captures the true non-linear
     relationship between fatigue and performance.

3. Outlier Detection ("Genetic Freaks")
   – Players whose observed TE is more than 1.5 × IQR above the LOESS
     fitted value at their fatigue level → high-fatigue / high-efficiency.

All functions are pure: they take a DataFrame in, return a DataFrame or
scalar out.  No side effects.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score
from sklearn.preprocessing import StandardScaler
from statsmodels.nonparametric.smoothers_lowess import lowess

warnings.filterwarnings("ignore", category=UserWarning)

# ── Configuration ─────────────────────────────────────────────────────────────
EFFICIENCY_DROP_THRESHOLD: float = 10.0   # % drop that defines the break-point
MIN_OBSERVATIONS: int = 8                  # minimum rows for meaningful regression
LOESS_FRAC: float = 0.35                   # smoothing bandwidth (0-1)
OUTLIER_IQR_MULTIPLIER: float = 0.5        # how far above LOESS line → outlier


# ─────────────────────────────────────────────────────────────────────────────
# Data classes
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class RegressionResult:
    """Holds all outputs from the OLS fit."""
    intercept: float
    slope: float
    r2: float
    breakpoint_fatigue: float | None   # Fatigue_Score where TE drops ≥10%
    breakpoint_te: float | None        # Predicted TE at that point
    fitted_x: np.ndarray = field(default_factory=lambda: np.array([]))
    fitted_y: np.ndarray = field(default_factory=lambda: np.array([]))


@dataclass
class LoessResult:
    """Holds the LOESS smoothed curve."""
    x_smooth: np.ndarray
    y_smooth: np.ndarray


@dataclass
class ModelBundle:
    """Aggregates all modelling outputs for a player or squad."""
    ols: RegressionResult | None = None
    loess: LoessResult | None = None
    outliers: pd.DataFrame = field(default_factory=pd.DataFrame)
    n_observations: int = 0
    is_sufficient: bool = False        # True if enough data for modelling


# ─────────────────────────────────────────────────────────────────────────────
# OLS helpers
# ─────────────────────────────────────────────────────────────────────────────

def fit_ols(x: np.ndarray, y: np.ndarray) -> RegressionResult:
    """
    Fit a simple OLS line: TE = β₀ + β₁ × Fatigue_Score.

    Returns a RegressionResult including the estimated break-point where
    the model predicts a ≥10% efficiency drop relative to the intercept.
    """
    X = x.reshape(-1, 1)
    model = LinearRegression()
    model.fit(X, y)

    slope     = float(model.coef_[0])
    intercept = float(model.intercept_)
    y_pred    = model.predict(X)
    r2        = float(r2_score(y, y_pred))

    # Breakpoint: Fatigue_Score where TE = intercept - 10
    # β₀ + β₁ × F = β₀ - threshold  →  F = -threshold / β₁
    breakpoint_fatigue: float | None = None
    breakpoint_te: float | None      = None

    if slope < 0:   # efficiency declines with fatigue (expected case)
        target_te = intercept - EFFICIENCY_DROP_THRESHOLD
        bp_f = (target_te - intercept) / slope
        if 0 < bp_f < 2.0:   # sanity-check: within a plausible range
            breakpoint_fatigue = round(bp_f, 3)
            breakpoint_te      = round(intercept + slope * bp_f, 2)

    # Dense prediction line for plotting
    x_line = np.linspace(x.min(), x.max(), 200)
    y_line = intercept + slope * x_line

    return RegressionResult(
        intercept=round(intercept, 3),
        slope=round(slope, 3),
        r2=round(r2, 4),
        breakpoint_fatigue=breakpoint_fatigue,
        breakpoint_te=breakpoint_te,
        fitted_x=x_line,
        fitted_y=y_line,
    )


# ─────────────────────────────────────────────────────────────────────────────
# LOESS helpers
# ─────────────────────────────────────────────────────────────────────────────

def fit_loess(x: np.ndarray, y: np.ndarray, frac: float = LOESS_FRAC) -> LoessResult:
    """
    Fit LOWESS (Locally Weighted Scatterplot Smoothing) to (x, y).

    Parameters
    ----------
    frac : float
        Bandwidth: fraction of data used in each local regression.
        Smaller → more wiggly; larger → smoother.
    """
    # Filter near-identical x values that cause degenerate local regressions
    unique_mask = np.abs(np.diff(np.sort(x), prepend=-np.inf)) > 1e-9
    x_fit, y_fit = x[unique_mask], y[unique_mask]

    if len(x_fit) < 4:
        # Not enough distinct x values — return a flat line at the mean
        x_line = np.linspace(x.min(), x.max(), 100)
        return LoessResult(x_smooth=x_line, y_smooth=np.full_like(x_line, float(np.nanmean(y))))

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        smoothed = lowess(y_fit, x_fit, frac=frac, return_sorted=True)

    return LoessResult(
        x_smooth=smoothed[:, 0],
        y_smooth=smoothed[:, 1],
    )


# ─────────────────────────────────────────────────────────────────────────────
# Outlier detection ("Genetic Freaks")
# ─────────────────────────────────────────────────────────────────────────────

def detect_outliers(
    df: pd.DataFrame,
    loess_result: LoessResult,
    fatigue_col: str = "Fatigue_Score",
    efficiency_col: str = "Technical_Efficiency",
) -> pd.DataFrame:
    """
    Flag players whose observed TE is significantly ABOVE the LOESS
    curve at their fatigue level — i.e. they maintain elite efficiency
    even under high physical load.

    Returns a sub-DataFrame of outlier rows with an added column:
        'TE_Above_Expected' – how many points above the LOESS line.
    """
    if loess_result is None or df.empty:
        return pd.DataFrame()

    # Interpolate LOESS expected TE at each observation's fatigue score
    df = df.copy()
    df["_Expected_TE"] = np.interp(
        df[fatigue_col],
        loess_result.x_smooth,
        loess_result.y_smooth,
        left=np.nan,
        right=np.nan,
    )
    df["TE_Above_Expected"] = df[efficiency_col] - df["_Expected_TE"]

    # IQR-based threshold
    q75, q25 = (
        df["TE_Above_Expected"].quantile(0.75),
        df["TE_Above_Expected"].quantile(0.25),
    )
    iqr = q75 - q25
    upper_fence = q75 + OUTLIER_IQR_MULTIPLIER * iqr

    outliers = df[
        (df["TE_Above_Expected"] > upper_fence) &
        (df[fatigue_col] >= 0.35)   # must be genuinely fatigued to count
    ].copy()

    outliers = outliers.drop(columns=["_Expected_TE"])
    return outliers.sort_values("TE_Above_Expected", ascending=False)


# ─────────────────────────────────────────────────────────────────────────────
# Top-level pipeline
# ─────────────────────────────────────────────────────────────────────────────

def run_full_model(
    df: pd.DataFrame,
    fatigue_col: str = "Fatigue_Score",
    efficiency_col: str = "Technical_Efficiency",
) -> ModelBundle:
    """
    Run the full modelling pipeline on a (possibly filtered) DataFrame.

    Steps:
        1. Drop rows with NaN in key columns.
        2. If < MIN_OBSERVATIONS → return empty bundle.
        3. Fit OLS.
        4. Fit LOESS.
        5. Detect outliers vs. LOESS curve.

    Returns a ModelBundle.
    """
    analysis_df = df[[fatigue_col, efficiency_col]].dropna()
    n = len(analysis_df)

    bundle = ModelBundle(n_observations=n, is_sufficient=(n >= MIN_OBSERVATIONS))

    if not bundle.is_sufficient:
        return bundle

    x = analysis_df[fatigue_col].values.astype(float)
    y = analysis_df[efficiency_col].values.astype(float)

    # Sort by x for LOESS (required)
    sort_idx = np.argsort(x)
    x_sorted, y_sorted = x[sort_idx], y[sort_idx]

    bundle.ols   = fit_ols(x, y)
    bundle.loess = fit_loess(x_sorted, y_sorted)

    # Outlier detection on the full df (needs original player column)
    if "player" in df.columns:
        df_clean = df[[fatigue_col, efficiency_col, "player"] +
                       [c for c in ["squad", "date", "minutes", "Days_Rest"]
                        if c in df.columns]].dropna()
        bundle.outliers = detect_outliers(df_clean, bundle.loess)

    return bundle


def top_outlier_players(outliers: pd.DataFrame, n: int = 10) -> pd.DataFrame:
    """
    Aggregate per-player outlier statistics: how often they appear as
    outliers and their average TE_Above_Expected.
    """
    if outliers.empty or "player" not in outliers.columns:
        return pd.DataFrame()

    summary = (
        outliers.groupby("player")
        .agg(
            Outlier_Appearances=("player", "count"),
            Avg_TE_Above_Expected=("TE_Above_Expected", "mean"),
            Avg_Fatigue_Score=("Fatigue_Score", "mean"),
            Avg_Technical_Efficiency=("Technical_Efficiency", "mean"),
        )
        .round(2)
        .sort_values("Avg_TE_Above_Expected", ascending=False)
        .head(n)
        .reset_index()
    )
    return summary
