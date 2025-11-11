import streamlit as st
import pandas as pd
import numpy as np
from datetime import datetime, timedelta


def show_settings():
    st.title("📡 Data Pipeline Settings")
    st.subheader("Connect Real-Time Biosensor Data or Simulate Data")

    st.markdown("""
    ---
    🛠 **Data Requirements:**  
    Your data must include:  
    - `patient_id`
    - `timestamp`
    - `gait_speed`
    - `posture_angle`
    - `step_count`
    - `activity_transition`
    - `posture_instability`

    Accepted formats: **CSV Upload**, **API Feed** (JSON), or **Simulation**.
    ---
    """)

    option = st.radio(
        "Choose your Data Input Method:",
        ('🔗 Connect to API', '🧪 Simulate Data')
    )

    if 'clinic_site' not in st.session_state:
        st.warning("⚠️ Please select a Clinic Site from the Dashboard first!")
        return

    current_clinic = st.session_state['clinic_site']

    if option == '🔗 Connect to API':
        st.info("🔗 API Connection Feature (Placeholder). Coming Soon!")

    elif option == '🧪 Simulate Data':
        st.success(f"🧪 Simulating realistic biosensor data for **{current_clinic}**...")

        n_patients = st.slider("Select number of patients to simulate:", 5, 100, 20)
        hours = st.slider("Select number of past hours to simulate:", 12, 72, 48)

        simulated_data = simulate_biosensor_data(n_patients, hours)
        st.markdown("Preview Data")
        st.dataframe(simulated_data.head(10))

        if st.button("✅ Confirm & Save Simulated Data"):
            if 'clinic_data' not in st.session_state:
                st.session_state['clinic_data'] = {}

            st.session_state['clinic_data'][current_clinic] = simulated_data
            st.success(f"✅ Data successfully loaded for {current_clinic} and ready for risk prediction!")

    st.markdown("---")
    if st.button("⬅️ Return to Dashboard"):
        st.switch_page("Dashboard")


# 🧪 Helper Function
def simulate_biosensor_data(n_patients, hours):
    patient_ids = [f"P{str(i).zfill(3)}" for i in range(1, n_patients + 1)]
    timestamps = [datetime.now() - timedelta(hours=i) for i in range(hours)]

    data = []
    for pid in patient_ids:
        for ts in timestamps:
            data.append({
                'patient_id': pid,
                'timestamp': ts,
                'gait_speed': np.random.uniform(0.3, 1.2),
                'posture_angle': np.random.uniform(10, 70),
                'step_count': np.random.randint(0, 500),
                'activity_transition': np.random.randint(0, 5),
                'posture_instability': np.random.uniform(0, 1),
            })

    df = pd.DataFrame(data)
    return df