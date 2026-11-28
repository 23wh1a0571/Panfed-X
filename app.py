import streamlit as st
from core.db import init_db, get_all_reports
from core.connectors import init_enterprise_db
from ui.styles import apply_clinical_theme
from ui.auth_view import render_auth_gateway
from ui.patient_view import render_patient_portal
from ui.admin_view import render_admin_portal
from ui.doctor_view import render_doctor_workstation

st.set_page_config(
    page_title="PanFed-X — Hospital Clinical AI & Patient Suite",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="expanded",
)

init_db()
init_enterprise_db()
apply_clinical_theme()

if "auth_user" not in st.session_state:
    st.session_state["auth_user"] = None

if st.session_state["auth_user"] is None:
    render_auth_gateway()
    st.stop()

user = st.session_state["auth_user"]
all_reports = get_all_reports()

if user["role"] == "Patient":
    render_patient_portal(user, all_reports)
elif user["role"] == "Admin":
    render_admin_portal(user, all_reports)
else:
    render_doctor_workstation(user, all_reports)