import streamlit as st
from app_pages import dashboard, settings, technical_specs

# Set page config
st.set_page_config(page_title="Fall Risk Stratification Platform", layout="wide")

# Initialize session state for login
if 'logged_in' not in st.session_state:
    st.session_state['logged_in'] = False
if 'username' not in st.session_state:
    st.session_state['username'] = ""

# Landing Page (Login)
if not st.session_state['logged_in']:
    st.title("🏥 Fall Risk Stratification Platform")
    st.subheader("Login")
    username = st.text_input("Enter your name")
    if st.button("Login"):
        if username:
            st.session_state['logged_in'] = True
            st.session_state['username'] = username
        else:
            st.error("Please enter your name to login.")
else:
    # Show Navigation Menu
    page = st.sidebar.selectbox("Navigation", ("Dashboard", "Settings", "Technical Specifications"))

    if page == "Dashboard":
        dashboard.show_dashboard()
    elif page == "Settings":
        settings.show_settings()
    elif page == "Technical Specifications":
        technical_specs.show_technical_specs()