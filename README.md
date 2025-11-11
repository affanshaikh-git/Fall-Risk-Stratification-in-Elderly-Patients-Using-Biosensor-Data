# Fall Risk Stratification in Elderly Patients Using Biosensor Data

End-to-end case study showing how biosensor telemetry can be transformed into a production-ready fall-risk stratification workflow for geriatric care teams. The repo bundles exploratory analysis, feature engineering, model development, interpretability, and a lightweight Streamlit dashboard for clinical review.

## Repository Highlights
- **Rich exploratory notebooks** &mdash; deep dives into missingness, class imbalance, posture instability, circadian effects, and temporal behavior prior to a fall.
- **Iterative modeling** &mdash; Random Forest and tuned XGBoost pipelines with SMOTE balancing, threshold calibration, and SHAP-based interpretability.
- **Clinical narrative** &mdash; supplemental project brief plus model and regulatory cards that explain objectives, assumptions, and deployment guardrails.
- **Interactive dashboard** &mdash; Streamlit app that simulates biosensor feeds, runs the trained model (`best_xgb.pkl`), and stratifies patients by persistent/peak risk.

## Project Structure

| Path | Description |
| --- | --- |
| `fall_risk_biosensor.ipynb` | Primary notebook. Full EDA, feature engineering (rolling windows, deltas, composite scores), modeling, interpretability, and deployment notes. |
| `fall_risk_biosensor_v2.ipynb` | Lightweight companion notebook that focuses on loading data and reusing engineered features for quick demos. |
| `fall_risk_sensor_data.csv` | Base biosensor dataset (24k rows &times; 7 cols) with `patient_id`, timestamped vitals, activity type, and binary `fall_event`. |
| `fall_risk_enhanced.csv` | Feature-enriched table (29 cols) including rolling statistics, circadian bins, care-site metadata, and engineered composite risk factors. |
| `fall_risk_model.pkl` / `fall_risk_sensor_table.db` | Serialized experiment artifacts (final model checkpoint + SQLite version of the enriched dataset). |
| `fall_risk_dashboard/` | Streamlit experience for care teams. Includes `app.py`, page modules, `best_xgb.pkl`, and `requirements.txt`. |
| `Model Card - …`, `Regulatory Model Card.md`, `Project - …` | Narrative documentation covering business context, safety mitigations, and compliance posture. |

## Data Notes
- **Label sparseness**: Only ~0.5 % of windows are labeled as falls (121 / 24,000), driving heavy use of SMOTE and recall-optimized thresholds.
- **Missingness**: `gait_speed` and `posture_angle` have ~20 % gaps; notebooks evaluate KNN vs. forward-fill strategies to retain cadence signals.
- **Temporal context**: Enhanced dataset injects hour-of-day, day-of-week, lagged deltas, rolling statistics, and composite instability/fatigue scores to capture pre-fall drift.

## Modeling Overview
1. **EDA + Feature Design**  
   Visualized gait/posture distributions, activity transitions, circadian patterns, and patient-level heterogeneity. Built behavior-aware features (rolling mean/std, transition sums, lag deltas, composite risk tiers).
2. **Baseline Random Forest**  
   Stratified split (train/test), class weighting plus SMOTE to counter minority label (falls). Evaluated via confusion matrices, precision/recall/F1, ROC-AUC, and calibrated decision thresholds for “early warning” use.
3. **XGBoost Upgrade**  
   RandomizedSearchCV tuning over depth, learning rate, gamma, and subsample. Exported the best estimator (saved as `best_xgb.pkl`) and benchmarked against RF with ROC curves and classification reports.
4. **Interpretability**  
   Global SHAP summary plots and patient-level force plots to explain instability drivers and support clinician trust.
5. **Ops Considerations**  
   Notebook sections outline FastAPI deployment, monitoring, and safe model reload practices. Regulatory model card captures audit needs and risk mitigations.

## Streamlit Dashboard
- Launch with:
  ```bash
  cd fall_risk_dashboard
  pip install -r requirements.txt
  streamlit run app.py
  ```
- Features:
  - Simple “login” landing page with clinic selector.
  - Settings page can **simulate biosensor feeds** for a chosen clinic (adjust patient count and history length).
  - Dashboard triggers inference (`best_xgb.pkl`), shows persistent vs. peak risk stratification, and enables bar-chart interaction via `streamlit-plotly-events`.
  - Technical Specs page is a placeholder for deployment notes; extend with details from the notebook/model cards as needed.

## Working With the Notebooks
1. Create an environment (Python ≥3.10) and install scientific stack: `pandas`, `numpy`, `scikit-learn`, `xgboost`, `imbalanced-learn`, `shap`, `matplotlib`, `seaborn`, `joblib`, `fastapi`.
2. Open `fall_risk_biosensor.ipynb` in Jupyter or VS Code. The outputs are cleared for Git, so re-run cells to regenerate plots/tables.
3. Use `fall_risk_biosensor_v2.ipynb` when you need a trimmed walkthrough (load engineered data, refresh metrics, or export the model quickly).

## Next Ideas
1. Package notebook pipelines into reusable modules (e.g., `src/feature_engineering.py`) for easier unit testing.
2. Add automated evaluation scripts plus CI checks (lint + smoke tests for the Streamlit app).
3. Expand the Technical Specs page with monitoring KPIs, alert thresholds, and governance hooks sourced from the regulatory card.

---

For any stakeholders reviewing this portfolio piece, start with the project brief (`Project - …`), skim the model card, then dive into the main notebook or launch the dashboard to experience the workflow end-to-end.
