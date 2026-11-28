import streamlit as st
from core.db import register_user, authenticate_user
from core.connectors import log_activity


def render_auth_gateway():
    st.markdown("""
    <div class='top-bar'>
        <div class='brand-left'>
            <div class='brand-icon'>🩺</div>
            <div>
                <p class='brand-title'>PanFed-X Hospital Clinical AI &amp; Patient Suite</p>
                <p class='brand-sub'>Doctor Workstation • Patient Care &amp; Nutrition Portal • Hospital &amp; Federated Admin</p>
            </div>
        </div>
        <span class='live-badge'>🔒 Multi-Tenant Hospital RBAC</span>
    </div>
    """, unsafe_allow_html=True)

    _, mid, _ = st.columns([0.85, 1.3, 0.85])
    with mid:
        with st.container(border=True):
            auth_mode = st.tabs(["Sign In", "Register Account"])

            with auth_mode[0]:
                login_role = st.radio("Select Portal Role", ["Doctor", "Patient", "Admin"], horizontal=True, key="login_role")
                role_hints = {
                    "Doctor": ("DOC01", "Enter your hospital clinician identifier"),
                    "Patient": ("P009", "Enter your assigned patient identifier"),
                    "Admin": ("ADM01", "Enter your hospital administrator identifier"),
                }
                sample_id, hint_text = role_hints[login_role]
                login_id = st.text_input(f"User ID (e.g., {sample_id})", placeholder=sample_id, key="login_id")
                st.caption(hint_text)
                login_pw = st.text_input("Password / PIN", type="password", placeholder="Enter password or PIN", key="login_pw")

                if st.button("Sign In to Portal", type="primary", use_container_width=True, key="btn_signin"):
                    user_rec, msg = authenticate_user(login_id, login_pw, login_role)
                    if user_rec:
                        st.session_state["auth_user"] = user_rec
                        log_activity(user_rec["user_id"], user_rec["role"], "User Signed In")
                        st.rerun()
                    else:
                        st.error(msg)

            with auth_mode[1]:
                reg_role = st.radio("Register Role", ["Doctor", "Patient", "Admin"], horizontal=True, key="reg_role")
                reg_id = st.text_input("Choose User ID", placeholder="DOC01, P009, or ADM01", key="reg_id")
                st.caption("Unique identifier for your hospital portal")
                reg_name = st.text_input("Full Name", placeholder="Dr. Ananya Rao", key="reg_name")
                st.caption("Displayed on clinical reports and audit logs")

                if reg_role in ("Doctor", "Admin"):
                    c_org1, c_org2 = st.columns(2)
                    reg_hosp = c_org1.selectbox(
                        "Hospital Node",
                        ["Hospital Alpha (Node A)", "Hospital Beta (Node B)", "Hospital Gamma (Node C)"],
                        key="reg_hosp",
                    )
                    if reg_role == "Doctor":
                        reg_dept = c_org2.selectbox(
                            "Department",
                            ["Abdominal Radiology", "Surgical Oncology", "Gastroenterology"],
                            key="reg_dept",
                        )
                    else:
                        reg_dept = "Hospital Governance & Federated Ops"
                        c_org2.info("Governance & Federated Ops")
                else:
                    reg_hosp, reg_dept = "Assigned Care Center", "Patient"
                    st.info("Assigned Care Center • Your patient record is strictly isolated to your Patient ID.")

                reg_pw = st.text_input("Create Password / PIN (min 4 chars)", type="password", placeholder="Minimum 4 characters", key="reg_pw")

                if st.button("Create Hospital Account", type="primary", use_container_width=True, key="btn_register"):
                    ok, msg = register_user(reg_id, reg_name, reg_role, reg_pw, reg_hosp, reg_dept)
                    if ok:
                        log_activity(reg_id, reg_role, "New Account Registered")
                        st.success(msg)
                    else:
                        st.error(msg)

    st.markdown("""
    <div class='auth-footer'>
        <span>PanFed-X Clinical AI Suite • Differential Privacy &amp; ABDM/HIPAA Audit Active</span>
        <span class='auth-footer-mono'>FedProx v2.4 • 3D DenseNet-121 + Grad-CAM</span>
    </div>
    """, unsafe_allow_html=True)