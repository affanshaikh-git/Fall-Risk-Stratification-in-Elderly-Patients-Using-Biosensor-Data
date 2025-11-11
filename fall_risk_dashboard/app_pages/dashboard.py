import pandas as pd
import numpy as np
import streamlit as st
import joblib
import plotly.express as px
from streamlit_plotly_events import plotly_events

# -------------------------------
# Utility Functions
# -------------------------------

def engineer_features(df):
    df = df.sort_values(['patient_id', 'timestamp'])

    df['rolling_mean_gait_6h'] = df.groupby('patient_id')['gait_speed'].transform(
        lambda x: x.rolling(6, min_periods=1).mean())
    df['rolling_std_posture_6h'] = df.groupby('patient_id')['posture_angle'].transform(
        lambda x: x.rolling(6, min_periods=1).std())
    df['rolling_step_sum_6h'] = df.groupby('patient_id')['step_count'].transform(
        lambda x: x.rolling(6, min_periods=1).sum())
    df['rolling_transition_sum_6h'] = df.groupby('patient_id')['activity_transition'].transform(
        lambda x: x.rolling(6, min_periods=1).sum())

    df['delta_gait_speed_6h'] = df.groupby('patient_id')['gait_speed'].transform(lambda x: x.diff())
    df['delta_posture_std_6h'] = df.groupby('patient_id')['posture_angle'].transform(
        lambda x: x.diff().rolling(6, min_periods=1).std())

    df['composite_instability_score'] = df['posture_instability']
    df['composite_fatigue_score'] = (df['step_count'] < 100).astype(int)

    df['hour'] = pd.to_datetime(df['timestamp']).dt.hour
    df['is_night'] = df['hour'].apply(lambda x: 1 if (x >= 22 or x <= 5) else 0)

    df['risk_tier_high'] = (df['is_night'] & (df['posture_angle'] > 50)).astype(int)
    df['risk_tier_medium'] = ((df['is_night']) & (df['posture_angle'] > 40)).astype(int)
    df['risk_tier_low'] = ((df['is_night']) & (df['posture_angle'] <= 40)).astype(int)

    df.fillna(0, inplace=True)

    return df


def sync_and_predict():
    st.info("🔄 Syncing and predicting fall risk...")

    current_clinic = st.session_state.get('clinic_site')
    clinic_data_dict = st.session_state.get('clinic_data', {})

    if current_clinic not in clinic_data_dict:
        st.error(f"❌ No data available for {current_clinic}. Please simulate or connect data first.")
        return

    df = clinic_data_dict[current_clinic].copy()
    df_fe = engineer_features(df)

    # Load Model
    model = joblib.load("best_xgb.pkl")

    X_features = df_fe[['rolling_mean_gait_6h', 'rolling_std_posture_6h', 'rolling_step_sum_6h',
                        'rolling_transition_sum_6h', 'delta_gait_speed_6h', 'delta_posture_std_6h',
                        'composite_instability_score', 'composite_fatigue_score',
                        'risk_tier_high', 'risk_tier_low', 'risk_tier_medium']]

    preds = model.predict_proba(X_features)[:, 1]
    df_fe['predicted_fall_probability'] = preds
    df_fe['risk_category'] = pd.cut(preds, bins=[-np.inf, 0.33, 0.66, np.inf],
                                    labels=["Low Risk", "Medium Risk", "High Risk"])

    # Flag each window if probability > 0.3 ---
    df_fe['High_Risk_Window'] = (df_fe['predicted_fall_probability'] > 0.005).astype(int)

    # Aggregate: Persistent Risk Summary
    persistent_risk_pct = df_fe.groupby('patient_id')['High_Risk_Window'].mean()

    # Assign Persistent Risk Category
    def assign_persistent_risk(pct):
        if pct > 0.2:
            return 'High Persistent Risk'
        elif pct > 0.05:
            return 'Medium Persistent Risk'
        else:
            return 'Low Persistent Risk'

    persistent_risk_category = persistent_risk_pct.apply(assign_persistent_risk)
    persistent_risk_counts = persistent_risk_category.value_counts()
    persistent_risk_counts = persistent_risk_counts.reindex(
        ['Low Persistent Risk', 'Medium Persistent Risk', 'High Persistent Risk'],
        fill_value=0
    )

    # Summarize Persistent Risk

    persistent_risk_summary = persistent_risk_counts.reset_index()
    persistent_risk_summary.columns = ['persistent_risk_category', 'patient_count']

    # Debug tables
    st.markdown("### 🧪 Debug: Patient-Level High Risk Window %")
    st.dataframe(persistent_risk_pct.reset_index())

    st.markdown("### 🧪 Debug: Persistent Risk Summary Table")
    st.dataframe(persistent_risk_summary)

    # Save for later use
    st.session_state['persistent_risk_summary'] = persistent_risk_summary

    # Save full predictions
    st.session_state['clinic_predictions'] = df_fe

    # Aggregate: Peak Risk Summary (radial, risk level x time_block)
    peak_risk = df_fe.groupby('patient_id')['predicted_fall_probability'].max().reset_index()
    peak_risk.columns = ['patient_id', 'peak_fall_probability']

    st.session_state['peak_risk_summary'] = peak_risk

    st.success(f"✅ Synced and predicted risk for {current_clinic}!")

def show_patient_risk_graphs():
    if 'clinic_predictions' not in st.session_state:
        st.warning("⚠️ No predictions available yet. Please sync data first!")
        return

    st.markdown("### 📊 Clinic-Level Persistent Fall Risk Stratification")
    st.markdown("""
    📖 **Persistent Fall Risk:** Percentage of time windows during which a patient was in a high-risk state.
    """)
    persistent_risk_summary = st.session_state.get('persistent_risk_summary')

    if persistent_risk_summary is not None:

        # Ensure all categories exist
        #all_categories = ["Low Persistent Risk", "Medium Persistent Risk", "High Persistent Risk"]
        #persistent_risk_summary = persistent_risk_summary.set_index('persistent_risk_category').reindex(all_categories, fill_value=0).reset_index()

        # Make sure patient_count is numeric
        persistent_risk_summary['patient_count'] = pd.to_numeric(persistent_risk_summary['patient_count'],
                                                                 errors='coerce')

        # Only plot if data is meaningful
        if not persistent_risk_summary.empty and persistent_risk_summary['patient_count'].sum() > 0:
            fig = px.bar(
                persistent_risk_summary,
                x='persistent_risk_category',
                y='patient_count',
                title="Persistent Fall Risk Stratification",
                labels={'persistent_risk_category': 'Persistent Risk Category', 'patient_count': 'Number of Patients'},
                color='persistent_risk_category',
                color_discrete_map={"Low Persistent Risk": "green", "Medium Persistent Risk": "orange",
                                    "High Persistent Risk": "red"},
                height=500
            )
            fig.update_layout(
                xaxis_tickangle=-15,
                yaxis=dict(range=[0, max(persistent_risk_summary['patient_count'].max(), 1)])  # Start at 0, minimum 1
            )
            selected_points = plotly_events(fig, click_event=True)

            if selected_points:
                selected_category = persistent_risk_summary.iloc[selected_points[0]['pointIndex']][
                    'persistent_risk_category']
                st.success(f"✅ Selected Persistent Risk Category: {selected_category}")
        else:
            st.warning("No patients fall into persistent risk categories yet.")

    else:
        st.warning("No persistent risk summary available.")

    # Clinic-Level Peak Risk
    st.markdown("### 📊 Clinic-Level Peak Fall Risk (Probability)")
    st.markdown("""
    **Peak Fall Risk:** The highest predicted fall probability across the monitoring period.
    """)
    peak_risk = st.session_state.get('peak_risk_summary')

    if peak_risk is not None:
        fig_peak = px.bar(
            peak_risk,
            x='patient_id',
            y='peak_fall_probability',
            title="Peak Fall Probability per Patient",
            labels={'peak_fall_probability': 'Peak Fall Probability'},
            height=500
        )
        fig_peak.update_layout(xaxis_tickangle=-45)
        selected_peak = plotly_events(fig_peak, click_event=True)

        if selected_peak:
            selected_patient = peak_risk.iloc[selected_peak[0]['pointIndex']]['patient_id']
            st.success(f"✅ Selected Patient ID: {selected_patient}")


# -------------------------------
# Main Dashboard Page
# -------------------------------

def show_dashboard():
    st.title("🏥 Fall Risk Stratification Platform")
    st.subheader(f"Welcome, {st.session_state.get('username', 'Guest')}!")

    st.markdown("""
    ---
    **Instructions:**  
    This platform helps stratify elderly patients based on their fall risk using biosensor data.
    You can sync your clinic's data source, analyze patient risks, and generate clinical posters for shift handoffs.
    """)

    st.markdown(""" 
    - **Sync Data:** Refresh the latest patient risk scores.
    - **Data Source:** Manage how biosensor data is input.
    - **Clinical Poster:** 1-page patient risk summaries for clinical handoff.
    """)

    col1, col2 = st.columns(2)

    with col1:
        if st.button("📚 Technical Specifications"):
            st.switch_page("Technical Specifications")

    with col2:
        clinic_site = st.selectbox("🏥 Select Your Clinic Site:",
                                   ["Joshi Care Clinic", "Greenwood Senior Center", "Silver Oak Rehabilitation",
                                    "Horizons Clinic"])
        st.session_state['clinic_site'] = clinic_site

    st.markdown("---")

    col3, col4, col5 = st.columns(3)

    with col3:
        if st.button("🔄 Sync Data and Predict Risk"):
            sync_and_predict()
            # st.rerun()

    with col4:
        if st.button("➡️ Settings"):
            st.switch_page("Settings")

    with col5:
        if st.button("🖨 Generate Clinical Poster"):
            st.info("🖨 Clinical Poster Generation (Coming Soon!)")

    st.markdown("---")

    if 'clinic_predictions' in st.session_state:
        st.markdown(f"## 🧪 Risk Prediction Summary for {st.session_state.get('clinic_site', 'Unknown Clinic')}")
        show_patient_risk_graphs()
    else:
        st.warning("🔔 No predictions available yet. Please sync data first!")