# InjuryIQ — Athlete Recovery Risk Predictor

Morning check-in -> injury risk score + top driving factors. For athletic trainers and S&C coaches.

## Run locally
pip install -r requirements.txt
streamlit run app.py

## Stack
- Streamlit (UI)
- scikit-learn (logistic regression)
- Plotly (charts)
- Star schema: fact_training_session + dim_athlete + dim_date

Built for Sports Hack 2026 — Boston Tech Week.
