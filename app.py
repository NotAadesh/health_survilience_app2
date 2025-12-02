import streamlit as st
import pandas as pd
import numpy as np
import requests
from datetime import datetime, timedelta

# ============================================================
# APP CONFIG
# ============================================================
st.set_page_config(
    page_title="Health Crisis Management Suite",
    page_icon="🩺",
    layout="wide"
)

# ============================================================
# STYLES
# ============================================================
st.markdown("""
<style>
    .main-title {
        font-size: 32px;
        font-weight: 700;
        margin-bottom: 4px;
    }
    .sub-title {
        font-size: 16px;
        color: #666;
        margin-bottom: 20px;
    }
    .section-label {
        font-weight: 600;
        margin-top: 10px;
        margin-bottom: 4px;
    }
    .stTabs [data-baseweb="tab"] {
        font-size: 16px;
        padding: 8px 18px;
    }
</style>
""", unsafe_allow_html=True)

st.markdown(
    '<div class="main-title">🩺 Public Health Surveillance & Resource Command Center</div>',
    unsafe_allow_html=True,
)
st.markdown(
    '<div class="sub-title">Disease outbreak monitoring • Resource planning • Outcome forecasting (all linked)</div>',
    unsafe_allow_html=True,
)

# ============================================================
# DATA UTILS
# ============================================================
def simulate_cases(days: int = 90, base: int = 80) -> pd.DataFrame:
    """Generate synthetic daily case counts with random noise and occasional outbreaks."""
    rng = np.random.default_rng(seed=42)
    dates = [datetime.today() - timedelta(days=i) for i in range(days)][::-1]

    cases = []
    current = base
    for _ in range(days):
        shock = rng.normal(0, 0.12)
        current = max(5, current * (1 + shock))
        if rng.random() < 0.06:  # occasional outbreak
            current *= rng.uniform(1.8, 3.0)
        cases.append(int(current))

    return pd.DataFrame({"date": dates, "new_cases": cases})


def load_live_covid_data(country: str = "India", days: int = 120) -> pd.DataFrame:
    """Load real-time COVID data. If it fails, fallback to simulation."""
    url = f"https://disease.sh/v3/covid-19/historical/{country}?lastdays={days}"
    try:
        resp = requests.get(url, timeout=5)
        resp.raise_for_status()
        data = resp.json()
        timeline = data.get("timeline", data)
        cases_series = timeline["cases"]

        dates = list(cases_series.keys())
        cum_cases = [cases_series[d] for d in dates]
        daily = [cum_cases[0]] + [
            max(0, cum_cases[i] - cum_cases[i - 1]) for i in range(1, len(cum_cases))
        ]

        df = pd.DataFrame({"date": pd.to_datetime(dates), "new_cases": daily})
        return df.sort_values("date")
    except Exception:
        st.warning("⚠️ Could not load live API data. Using simulated data instead.")
        return simulate_cases(days=days)


@st.cache_data(show_spinner=False)
def get_data(source: str, country: str, days: int) -> pd.DataFrame:
    if source == "Simulated Data":
        return simulate_cases(days=days)
    else:
        return load_live_covid_data(country=country, days=days)


# ============================================================
# SIDEBAR – GLOBAL CONTROLS (SHARED BY ALL 3 MODELS)
# ============================================================
with st.sidebar:
    st.header("⚙️ Global Controls")

    data_source = st.radio("Data source", ["Simulated Data", "Live COVID-19 API"], index=0)

    history_days = st.slider("History window (days)", 30, 180, 90)
    country_name = "India"
    if data_source == "Live COVID-19 API":
        country_name = st.text_input("Country for API", value="India")

    st.markdown("---")
    st.subheader("🦠 Outbreak Detector Settings")
    det_window = st.slider("Detection window (days)", 7, 30, 14)
    det_sensitivity = st.slider("Sensitivity (mean + N × std)", 1.0, 3.0, 2.0, 0.5)

    st.markdown("---")
    st.subheader("📈 Forecast & Outcomes")
    forecast_horizon = st.slider("Forecast horizon (days)", 7, 60, 21)

    st.markdown("---")
    st.subheader("🏥 Resource Assumptions")
    bed_rate = st.slider("Hospitalization rate (% of cases needing beds)", 2, 40, 10) / 100.0
    icu_rate = st.slider("ICU / ventilator rate (% of cases)", 1, 10, 3) / 100.0
    vax_rate = st.slider("Vaccination / booster target (% of population)", 5, 100, 40) / 100.0

    cur_beds = st.number_input("Available hospital beds", 10, 1_000_000, 5_000)
    cur_vents = st.number_input("Available ventilators / ICU", 5, 100_000, 800)
    pop_size = st.number_input("Population covered", 10_000, 500_000_000, 5_000_000)

    st.markdown("---")
    st.caption("All three modules use these same settings → tightly integrated pipeline.")

# ============================================================
# CORE PIPELINE (SHARED COMPUTATION)
# ============================================================
df = get_data(data_source, country_name, history_days).sort_values("date")
df["7d_avg"] = df["new_cases"].rolling(7).mean()

latest_cases = int(df["new_cases"].iloc[-1])
latest_7d = float(df["7d_avg"].iloc[-1]) if not np.isnan(df["7d_avg"].iloc[-1]) else latest_cases
prev_7d = float(df["7d_avg"].iloc[-8]) if len(df) > 14 and not np.isnan(df["7d_avg"].iloc[-8]) else latest_7d
growth_factor = latest_7d / prev_7d if prev_7d > 0 else 1.0

# ---- MODEL 1: Outbreak Detector (GLOBAL) ----
recent = df.tail(det_window)
mu = recent["new_cases"].mean()
sigma = recent["new_cases"].std(ddof=0)
threshold = mu + det_sensitivity * sigma
df["outbreak_flag"] = df["new_cases"] > threshold
outbreaks = df[df["outbreak_flag"]]

# outbreak severity score (0–1) based on fraction of flagged days and sigma
if len(recent) > 0:
    frac_flagged = len(outbreaks[outbreaks["date"] >= recent["date"].iloc[0]]) / len(recent)
else:
    frac_flagged = 0.0
volatility_score = min(sigma / (mu + 1e-6), 3.0) / 3.0  # normalize
outbreak_severity = min(1.0, 0.6 * frac_flagged + 0.4 * volatility_score)

# ---- Simple Forecast used by both Model 2 & 3 ----
recent_cases = df["new_cases"].tail(14).to_numpy()
base_mean = recent_cases.mean() if len(recent_cases) > 0 else latest_cases

gf_clipped = float(min(max(growth_factor, 0.6), 1.5))
future_cases = []
last_val = base_mean

dates_future = []
last_date = df["date"].iloc[-1]

for t in range(1, forecast_horizon + 1):
    gf_t = 1 + (gf_clipped - 1) * np.exp(-t / 10)
    last_val = max(0, last_val * gf_t)
    future_cases.append(last_val)
    dates_future.append(last_date + timedelta(days=t))

total_future_cases = int(sum(future_cases))

df_future = pd.DataFrame({"date": dates_future, "new_cases": future_cases})

# ---- Model 2 shared outputs: Resource Needs ----
required_beds = int(total_future_cases * bed_rate)
required_vents = int(total_future_cases * icu_rate)
required_vax = int(pop_size * vax_rate)
beds_gap = required_beds - cur_beds
vents_gap = required_vents - cur_vents

# ---- Model 3: Combined Risk Level (uses growth + outbreak + resource gaps) ----
risk_score = 0.0
# growth component
if growth_factor >= 1.2:
    risk_score += 0.4
elif growth_factor >= 1.05:
    risk_score += 0.25
elif growth_factor >= 0.9:
    risk_score += 0.15
else:
    risk_score += 0.05

# outbreak component
risk_score += 0.4 * outbreak_severity

# capacity stress component
capacity_stress = 0.0
if required_beds > cur_beds:
    capacity_stress += min(1.0, (required_beds - cur_beds) / (cur_beds + 1e-6))
if required_vents > cur_vents:
    capacity_stress += min(1.0, (required_vents - cur_vents) / (cur_vents + 1e-6))
capacity_stress = min(1.0, capacity_stress)
risk_score += 0.2 * capacity_stress

# Map risk_score to label
if risk_score >= 0.7:
    risk_label = "🔴 High"
    risk_msg = "High risk: strong immediate interventions and surge planning required."
elif risk_score >= 0.45:
    risk_label = "🟠 Medium"
    risk_msg = "Medium risk: monitor closely, prepare staged interventions and resource ramp-up."
elif risk_score >= 0.25:
    risk_label = "🟢 Stable"
    risk_msg = "Stable: maintain measures and surveillance, but keep surge plans ready."
else:
    risk_label = "🔵 Low / Declining"
    risk_msg = "Low risk: cases under control and capacity comfortable, but continue monitoring."

# ============================================================
# TOP KPIs (from shared pipeline)
# ============================================================
c1, c2, c3, c4 = st.columns(4)
c1.metric("Latest Daily Cases", f"{latest_cases:,}")
c2.metric(
    "7-Day Avg",
    f"{latest_7d:,.0f}",
    f"{((latest_7d - prev_7d) / prev_7d * 100):+.1f}%" if prev_7d > 0 else "0%",
)
c3.metric("Approx Growth Factor (Rt-ish)", f"{growth_factor:.2f}")
c4.metric("Outbreak Severity (0–1)", f"{outbreak_severity:.2f}")

st.markdown("---")

# ============================================================
# TABS (3 MODELS – ALL USING SAME PIPELINE)
# ============================================================
tabs = st.tabs(
    [
        "🦠 Disease Outbreak Detector",
        "🏥 Resource Allocation Optimizer",
        "📈 Health Outcome Predictor",
    ]
)

# ============================================================
# TAB 1 – OUTBREAK DETECTOR (MODEL 1)
# ============================================================
with tabs[0]:
    st.header("🦠 Disease Outbreak Detector")

    st.markdown(
        "Uses the **shared case data** and your sidebar settings "
        "to flag **anomalous days** and compute an outbreak severity score.\n\n"
        "These outputs feed into the **Resource Optimizer** and **Outcome Predictor**."
    )

    st.markdown('<div class="section-label">Case Time Series</div>', unsafe_allow_html=True)
    st.line_chart(df.set_index("date")[["new_cases", "7d_avg"]])

    st.markdown('<div class="section-label">Detection Summary</div>', unsafe_allow_html=True)
    colA, colB, colC = st.columns(3)
    colA.metric("Window mean", f"{mu:,.1f}")
    colB.metric("Window std dev", f"{sigma:,.1f}")
    colC.metric("Threshold", f"{threshold:,.1f}")

    if outbreaks.empty:
        st.success("✅ No significant outbreak patterns detected under current settings.")
    else:
        st.error(
            f"⚠️ {len(outbreaks)} day(s) exceed the threshold — potential outbreak episodes."
        )
        st.dataframe(
            outbreaks[["date", "new_cases"]].rename(
                columns={"date": "Date", "new_cases": "Cases"}
            ),
            use_container_width=True,
        )

    st.caption(
        "Note: outbreak severity above directly feeds into the global risk level and "
        "affects resource urgency in the other tabs."
    )

# ============================================================
# TAB 2 – RESOURCE OPTIMIZER (MODEL 2)
# ============================================================
with tabs[1]:
    st.header("🏥 Resource Allocation Optimizer")

    st.markdown(
        "Uses the **same forecasted cases** from the pipeline and your **hospitalization/ICU rates** "
        "to compute required beds, ventilators, and vaccination targets."
    )

    st.markdown('<div class="section-label">Projected Case Load</div>', unsafe_allow_html=True)
    st.metric("Forecast horizon (days)", forecast_horizon)
    st.metric("Projected cases (total over horizon)", f"{total_future_cases:,}")

    st.markdown('<div class="section-label">Resource Requirements</div>', unsafe_allow_html=True)
    c1, c2, c3 = st.columns(3)
    c1.metric("Beds required", f"{required_beds:,}", f"Δ {beds_gap:+,} vs current")
    c2.metric("Ventilators required", f"{required_vents:,}", f"Δ {vents_gap:+,} vs current")
    c3.metric("Vaccination target", f"{required_vax:,} people")

    st.markdown("### 📝 Recommendations (Driven by Shared Forecast)")
    recs = []

    if beds_gap > 0:
        recs.append(
            f"- **Beds shortfall:** ~{beds_gap:,}. Plan surge capacity: field hospitals, repurposed wards, "
            "or coordinated patient transfers."
        )
    else:
        recs.append("- ✅ Bed capacity appears sufficient under current assumptions.")

    if vents_gap > 0:
        recs.append(
            f"- **ICU/ventilator shortfall:** ~{vents_gap:,}. Consider equipment rental, sharing agreements, "
            "and postponement of non-critical elective procedures."
        )
    else:
        recs.append("- ✅ ICU / ventilator capacity appears sufficient.")

    recs.append(
        f"- **Vaccination / booster push:** target ~{required_vax:,} people in the covered population."
    )

    st.markdown("\n".join(recs))

    st.caption(
        "These calculations use the **same forecasted cases** as the Outcome Predictor. "
        "Changing forecast horizon or growth assumptions in the sidebar changes both modules."
    )

# ============================================================
# TAB 3 – HEALTH OUTCOME PREDICTOR (MODEL 3)
# ============================================================
with tabs[2]:
    st.header("📈 Health Outcome Predictor")

    st.markdown(
        "Reuses the **shared case forecast** and integrates:\n"
        "- Growth factor (trend)\n"
        "- Outbreak severity (from Detector)\n"
        "- Capacity stress (from Resource Optimizer)\n\n"
        "to generate a **single global risk signal**."
    )

    combined = pd.concat(
        [
            df[["date", "new_cases"]].assign(series="Historical"),
            df_future[["date", "new_cases"]].assign(series="Projected"),
        ]
    )
    pivot = combined.pivot(index="date", columns="series", values="new_cases")

    st.markdown('<div class="section-label">Historical vs Projected Cases</div>', unsafe_allow_html=True)
    st.line_chart(pivot)

    st.markdown("### 🧭 Integrated Risk & Intervention Signal")
    colR1, colR2 = st.columns(2)
    colR1.metric("Global risk level", risk_label)
    colR2.metric("Composite risk score (0–1)", f"{risk_score:.2f}")

    st.write(risk_msg)

    st.markdown("### 🔗 Why this level?")
    st.markdown(
        f"- **Growth factor:** ~{growth_factor:.2f}  \n"
        f"- **Outbreak severity:** ~{outbreak_severity:.2f} (from Detector tab)  \n"
        f"- **Capacity stress:** driven by beds gap = {beds_gap:+,}, vents gap = {vents_gap:+,} (from Optimizer tab)"
    )

    st.caption(
        "All three models are wired into a single pipeline: changing parameters in the sidebar "
        "recomputes outbreak severity, resource gaps, and risk level together."
    )

# ============================================================
# FOOTER
# ============================================================
st.markdown("---")
st.caption(
    "Prototype Health Crisis Management Tool — Disease Outbreak Detector, "
    "Resource Allocation Optimizer, and Health Outcome Predictor are integrated "
    "through a shared data & risk pipeline."
)
