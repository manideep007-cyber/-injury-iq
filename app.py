import streamlit as st
import pandas as pd
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
import plotly.express as px
import plotly.graph_objects as go

st.set_page_config(page_title="InjuryIQ", page_icon="🏃", layout="wide")

@st.cache_data
def generate_data(n_athletes=50, days=30, seed=42):
    rng = np.random.default_rng(seed)
    rows = []
    for athlete_id in range(1, n_athletes + 1):
        base_fitness = rng.uniform(0.5, 1.5)
        prior_injuries = int(rng.integers(0, 4))
        for day in range(days):
            training_load = float(rng.uniform(100, 900))
            sleep_hours = float(np.clip(rng.normal(7, 1.5), 3, 10))
            soreness = int(rng.integers(1, 11))
            days_since_rest = int(rng.integers(0, 8))
            logit = (
                -3.5
                + 0.004 * training_load
                - 0.35 * sleep_hours
                + 0.20 * soreness
                + 0.25 * days_since_rest
                + 0.30 * prior_injuries
                - 0.5 * base_fitness
                + rng.normal(0, 0.5)
            )
            prob = 1 / (1 + np.exp(-logit))
            injured = int(rng.random() < prob)
            rows.append({
                "athlete_id": athlete_id,
                "day": day,
                "training_load": training_load,
                "sleep_hours": sleep_hours,
                "soreness": soreness,
                "days_since_rest": days_since_rest,
                "prior_injuries": prior_injuries,
                "injured_next_session": injured,
            })
    return pd.DataFrame(rows)

@st.cache_resource
def train_model(df):
    features = ["training_load", "sleep_hours", "soreness", "days_since_rest", "prior_injuries"]
    X = df[features]
    y = df["injured_next_session"]
    scaler = StandardScaler()
    Xs = scaler.fit_transform(X)
    model = LogisticRegression()
    model.fit(Xs, y)
    return model, scaler, features

df = generate_data()
model, scaler, features = train_model(df)

st.title("🏃 InjuryIQ")
st.markdown("**Athlete Recovery Risk Predictor** — Should they practice today?")
st.caption("Built for athletic trainers & S&C coaches. Morning check-in -> injury risk + top drivers.")

tab1, tab2, tab3 = st.tabs(["🎯 Predict Risk", "📊 Model Insights", "🗂 Data Schema"])

with tab1:
    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Today's check-in")
        training_load = st.slider("Planned training load (RPE x minutes)", 100, 900, 500, 10)
        sleep_hours = st.slider("Last night's sleep (hours)", 3.0, 10.0, 7.0, 0.5)
        soreness = st.slider("Morning soreness (1-10)", 1, 10, 4)
        days_since_rest = st.slider("Days since last rest day", 0, 7, 2)
        prior_injuries = st.slider("Prior injuries (last 12 mo)", 0, 5, 1)
        predict = st.button("🎯 Calculate risk", type="primary", use_container_width=True)

    with col2:
        if predict:
            X_input = np.array([[training_load, sleep_hours, soreness, days_since_rest, prior_injuries]])
            Xs_input = scaler.transform(X_input)
            risk = float(model.predict_proba(Xs_input)[0, 1])

            if risk < 0.25:
                level, color, rec = "LOW", "green", "✅ Cleared for full session."
            elif risk < 0.55:
                level, color, rec = "MODERATE", "orange", "⚠️ Modify: reduce volume 20-30% or limit high-impact drills."
            else:
                level, color, rec = "HIGH", "red", "🛑 Rest or active recovery only. Reassess tomorrow."

            st.subheader("Risk assessment")
            fig = go.Figure(go.Indicator(
                mode="gauge+number",
                value=risk * 100,
                title={"text": f"Risk: {level}"},
                gauge={
                    "axis": {"range": [0, 100]},
                    "bar": {"color": color},
                    "steps": [
                        {"range": [0, 25], "color": "#d4edda"},
                        {"range": [25, 55], "color": "#fff3cd"},
                        {"range": [55, 100], "color": "#f8d7da"},
                    ],
                },
            ))
            fig.update_layout(height=300, margin=dict(t=40, b=10))
            st.plotly_chart(fig, use_container_width=True)
            st.info(rec)

            st.subheader("Top 3 drivers for this athlete today")
            contrib = model.coef_[0] * Xs_input[0]
            driver_df = pd.DataFrame({"feature": features, "contribution": contrib})
            driver_df["abs"] = driver_df["contribution"].abs()
            top = driver_df.sort_values("abs", ascending=False).head(3)
            for _, row in top.iterrows():
                direction = "↑ increases" if row["contribution"] > 0 else "↓ decreases"
                st.write(f"• **{row['feature']}** — {direction} risk")
        else:
            st.info("👈 Fill in the check-in and click **Calculate risk**.")

with tab2:
    st.subheader("Overall feature importance")
    imp = pd.DataFrame({"feature": features, "weight": model.coef_[0]})
    imp["abs"] = imp["weight"].abs()
    imp = imp.sort_values("abs", ascending=False)
    fig = px.bar(imp, x="weight", y="feature", orientation="h",
                 title="Logistic regression coefficients (standardized)")
    st.plotly_chart(fig, use_container_width=True)
    st.write(f"**{len(df):,} sessions** across **{df['athlete_id'].nunique()} athletes** over {df['day'].nunique()} days")
    st.write(f"Injury rate in training data: **{df['injured_next_session'].mean() * 100:.1f}%**")
    st.dataframe(df.describe())

with tab3:
    st.subheader("Star schema (dimensional model)")
    st.markdown("""
**fact_training_session** *(grain: one athlete, one day)*
- `athlete_id` -> dim_athlete
- `day` -> dim_date
- `training_load`, `sleep_hours`, `soreness`, `days_since_rest`
- `injured_next_session` *(target)*

**dim_athlete**: `athlete_id` (PK), `name`, `sport`, `position`, `prior_injuries`, `base_fitness`

**dim_date**: `day` (PK), `week`, `month`, `season_phase`

*Same schema scales from one athlete to an entire club.*
    """)
    st.subheader("Sample fact rows")
    st.dataframe(df.head(20))

st.markdown("---")
st.caption("Sports Hack 2026 · Boston Tech Week · Manideep Mallurwar")
