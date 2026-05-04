# ⚡ The Fatigue-Efficiency Frontier

**Bundesliga & Premier League Physical Load Analytics Platform**

A research-backed Streamlit application that quantifies how *fixture congestion*
and *physical load* correlate with technical performance decay in professional
football players — using the **DSSH Fatigue Index** and LOESS regression.

---

## 📸 Features at a Glance

| Feature | Description |
|---------|-------------|
| **DSSH Fatigue Index** | Rolling 7-day minutes × inverse rest days |
| **Performance Decay Curve** | LOESS smoothing over scatter of Fatigue vs Technical Efficiency |
| **OLS Break-Point** | Fatigue score threshold where efficiency drops >10% |
| **⚡ Genetic Freaks** | Outlier detection: players exceeding expected TE under fatigue |
| **🔴 Rotation Advisor** | Red-Zone table with per-player recovery recommendations |
| **Season Timeline** | Dual-axis: Fatigue Score + Technical Efficiency over time |
| **Research Notes** | Physiological basis, formula rationale, full references |

---

## 🚀 Quick Start

### 1. Clone / download the project
```bash
git clone <repo-url>
cd fatigue_frontier
```

### 2. Create a virtual environment (recommended)
```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

### 4. Run the app
```bash
streamlit run app.py
```

Open `http://localhost:8501` in your browser.

---

## 🗂️ Project Structure

```
fatigue_frontier/
├── app.py                    # Streamlit entry point
├── requirements.txt
├── README.md
├── cache/                    # Auto-created: Parquet cache for FBRef data
├── data/                     # Optional: manually placed CSV files
└── src/
    ├── __init__.py
    ├── data_acquisition.py   # FBRef scraping via soccerdata + caching
    ├── feature_engineering.py# DSSH Fatigue Index + Technical Efficiency
    ├── modeling.py           # OLS, LOESS, outlier detection
    ├── visualizations.py     # All Plotly chart factories
    └── mock_data.py          # Synthetic demo data (offline mode)
```

---

## ⚙️ Configuration

### Data Source Toggle
In the sidebar:
- **OFF** (default): Instant synthetic 2024/25 data. No network required.
- **ON**: Live FBRef scraping via `soccerdata`. First load: 1–3 minutes.
  - Rate-limited to ~20 req/min (3.5s sleep between calls)
  - Results are cached as Parquet files in `/cache/` — subsequent loads are instant.

### FBRef Rate Limiting
FBRef enforces a crawler rate limit. The app handles this with:
```python
time.sleep(3.5)   # between stat category requests
```
If you hit a 429 / ban, wait 10–15 minutes and re-run with the cache intact.

---

## 📐 The DSSH Formula

$$\text{Fatigue\_Score} = \frac{\text{Rolling\_7D\_Minutes}}{180} \times \frac{1}{\text{Days\_Rest} + 1}$$

| Score Range | Band | Recommendation |
|-------------|------|----------------|
| 0.00 – 0.20 | 🟢 Low | Start freely |
| 0.20 – 0.40 | 🟡 Moderate | Standard minutes |
| 0.40 – 0.60 | 🟠 High | Sub at 60–70 min |
| 0.60 + | 🔴 Critical | Rest / rotate |

---

## 🧪 Running with Real FBRef Data

Enable "Use Live FBRef Data" in the sidebar. The app will:
1. Call `soccerdata.FBref` for `passing`, `possession`, and `defense` match logs.
2. Merge and cache the result to `cache/<league>__<season>__merged.parquet`.
3. Engineer features and render all charts.

> **Note**: `soccerdata` requires `lxml` and `beautifulsoup4`. Both are in `requirements.txt`.

---

## 📚 Scientific References

1. Bangsbo et al. (2006) — Physical demands of elite football. *J Sports Sci*
2. Buchheit & Simpson (2017) — Player-tracking technology. *IJSPP*
3. Dupont et al. (2010) — Effect of 2 matches/week on performance. *AJSM*
4. Krustrup et al. (2011) — Glycogen resynthesis post-match. *Eur J Appl Physiol*
5. Mohr et al. (2003) — Match performance and fatigue development. *J Sports Sci*
6. Nedelec et al. (2014) — Recovery kinetics post-match. *JSCR*

---

## 🛠️ Tech Stack

- **Streamlit** — UI framework
- **Plotly** — Interactive charts
- **scikit-learn** — OLS linear regression
- **statsmodels** — LOESS/LOWESS smoothing
- **soccerdata** — FBRef data access
- **pandas / numpy** — Data wrangling
