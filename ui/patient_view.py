import streamlit as st
from core.db import get_patient_report, save_patient_symptoms, get_patient_symptoms
from core.connectors import (
    log_activity,
    fetch_live_fhir_and_history,
    get_patient_extras,
    update_patient_extras,
    LANGUAGE_CODES,
    generate_voice_audio_bytes,
)
from ui.styles import TIERS, translate_ui_text
from ui.ai_engine import build_plain_patient_summary_txt
from ui.chatbot import render_floating_chatbot


def render_patient_portal(user: dict, all_reports: list):
    pid = user["user_id"].strip().upper()
    extras = get_patient_extras(pid)
    ehr = fetch_live_fhir_and_history(pid, all_reports)

    with st.sidebar:
        st.markdown(f"""
        <div style='display:flex;align-items:center;gap:10px;padding-bottom:14px;border-bottom:1px solid #3F4850;margin-bottom:14px;'>
            <div class='brand-icon' style='width:36px;height:36px;font-size:18px;'>❤️</div>
            <div>
                <div class='brand-title' style='font-size:16px;'>PanFed-X</div>
                <div class='brand-sub'>Patient Care Portal</div>
            </div>
        </div>
        <div class='status-banner' style='padding:12px 14px;margin-bottom:16px;'>
            <div class='kicker' style='margin-bottom:2px;'>Patient Profile</div>
            <div style='font-size:15px;font-weight:600;color:#DFE3E8;'>{user['full_name']}</div>
            <div style='font-family:"Source Code Pro",monospace;font-size:12px;color:#BFC7D2;margin-top:2px;'>ID: {pid}</div>
            <div style='font-family:"Source Code Pro",monospace;font-size:12px;color:#89929B;margin-top:2px;'>ABHA: {ehr['abha_id']}</div>
        </div>
        """, unsafe_allow_html=True)

        lang = st.selectbox("Select Language", list(LANGUAGE_CODES.keys()), key=f"lang_{pid}")

        with st.container(border=True):
            st.toggle("Privacy Shield", value=True, key=f"priv_{pid}")

        st.divider()
        if st.button("Sign Out", use_container_width=True):
            st.session_state["auth_user"] = None
            st.rerun()

    st.markdown(f"""
    <div class='top-bar'>
        <div>
            <p class='brand-title' style='font-size:22px;'>Patient Care &amp; Nutrition Portal — {user['full_name']} ({pid})</p>
            <p class='brand-sub'>Doctor Diagnosis Summary • Personalized Nutrition Plan • Symptom Reporting</p>
        </div>
        <span class='live-badge'>🔒 Isolated Patient Record</span>
    </div>
    """, unsafe_allow_html=True)

    rep = get_patient_report(pid)
    sym_rec = get_patient_symptoms(pid)

    col_left, col_right = st.columns([7, 5])

    with col_left:
        if not rep:
            st.info(translate_ui_text(
                f"No released scan found for {pid} yet. Once your doctor reviews your MRI, your report and nutrition plan will appear here.",
                lang,
            ))
            pat_ctx = {"patient_id": pid, "badge": "Under Review", "symptoms": sym_rec["symptoms"], "notes": sym_rec.get("notes", "")}
        elif not extras["release_approved"]:
            st.warning(translate_ui_text(
                "Your scan is currently under specialist review. Your doctor will release your report and nutrition plan shortly.",
                lang,
            ))
            pat_ctx = {"patient_id": pid, "badge": "Clinician Review In Progress", "symptoms": sym_rec["symptoms"], "notes": sym_rec.get("notes", "")}
        else:
            tier = TIERS[rep["risk_idx"]]
            hdr_res = translate_ui_text("Your Scan Result", lang)
            hdr_diet = translate_ui_text("Personalized Pancreas-Friendly Nutrition Plan", lang)
            hdr_scheme = translate_ui_text("Government Health Scheme Eligibility", lang)
            local_msg = translate_ui_text(rep["patient_msg"], lang)
            local_diet = translate_ui_text(tier["diet"], lang)

            card_bg = "#93000A" if rep["risk_idx"] == 2 else ("#D07D1C" if rep["risk_idx"] == 1 else "#064E3B")
            card_fg = "#FFDAD6" if rep["risk_idx"] == 2 else ("#210E00" if rep["risk_idx"] == 1 else "#A7F3D0")

            st.markdown(
                f"<div style='background-color:{card_bg};color:{card_fg};border:1px solid {tier['color']};border-radius:12px;padding:18px 20px;margin-bottom:14px;'>"
                f"<div style='font-size:11.5px;font-weight:700;text-transform:uppercase;letter-spacing:0.4px;'>{hdr_res} ({lang})</div>"
                f"<div style='font-family:\"Red Hat Display\",sans-serif;font-size:21px;font-weight:700;margin:4px 0 8px 0;'>{tier['badge']}</div>"
                f"<div style='font-size:15.5px;line-height:1.45;'>{local_msg}</div>"
                f"</div>",
                unsafe_allow_html=True,
            )

            v_col1, v_col2 = st.columns(2)
            with v_col1:
                if st.button("🔊 Play Voice Summary", type="primary", use_container_width=True, key=f"tts_{pid}"):
                    audio_mp3 = generate_voice_audio_bytes(local_msg, lang)
                    if audio_mp3:
                        st.audio(audio_mp3, format="audio/mp3", autoplay=True)
                    else:
                        st.warning("Voice audio requires an active internet connection.")
            with v_col2:
                st.download_button(
                    "📥 Download Care Summary",
                    build_plain_patient_summary_txt(rep, local_msg, local_diet, ehr["scheme"]),
                    file_name=f"CareSummary_{pid}.txt",
                    use_container_width=True,
                )

            c1, c2, c3 = st.columns(3)
            c1.metric("Doctor", f"Dr. {rep['doctor_name']}")
            c2.metric("Cyst Size", f"{rep['diameter_mm']} mm")
            c3.metric("Next Visit", str(rep["followup_date"])[:10])

            st.markdown(
                f"<div class='status-banner' style='margin-top:12px;'>"
                f"<div class='kicker'>{hdr_diet}</div>"
                f"<p style='margin:0;color:#DFE3E8;font-size:14.5px;line-height:1.5;'>{local_diet}</p>"
                f"</div>",
                unsafe_allow_html=True,
            )

            st.markdown(
                f"<div class='status-banner'>"
                f"<div class='kicker' style='color:#34D399;'>{hdr_scheme}</div>"
                f"<p style='margin:0;color:#DFE3E8;font-size:14px;'>"
                f"<b>Coverage Status:</b> {ehr['scheme']} • Health ID: "
                f"<span style='font-family:\"Source Code Pro\",monospace;color:#93CCFF;'>{ehr['abha_id']}</span>"
                f"</p></div>",
                unsafe_allow_html=True,
            )

            # Upcoming Appointment & MRI Prep Card
            with st.container(border=True):
                ap_col1, ap_col2 = st.columns([2.2, 1.0])
                with ap_col1:
                    st.markdown(
                        f"<div class='kicker' style='margin-bottom:4px;'>UPCOMING APPOINTMENT &amp; MRI PREP</div>"
                        f"<div style='font-size:16px;font-weight:600;color:#DFE3E8;'>{rep['followup_date']}</div>"
                        f"<div style='font-size:12.5px;color:#BFC7D2;margin-top:2px;'>Dr. {rep['doctor_name']} • 6-hour fasting prior to contrast MRI</div>",
                        unsafe_allow_html=True,
                    )
                with ap_col2:
                    st.markdown("<div style='height:8px;'></div>", unsafe_allow_html=True)
                    if st.button("✅ Confirm Visit", use_container_width=True, key=f"confirm_visit_{pid}"):
                        log_activity(pid, "Patient", f"Confirmed Follow-Up Visit ({rep['followup_date']})", pid)
                        st.success("Visit confirmed!")

            pat_ctx = {**rep, "patient_id": pid, "nutrition_plan": tier["diet"], "symptoms": sym_rec["symptoms"], "notes": sym_rec.get("notes", "")}

    with col_right:
        with st.container(border=True):
            st.markdown("<div style='font-size:16px;font-weight:600;color:#DFE3E8;margin-bottom:10px;'>Send Symptoms to Your Doctor</div>", unsafe_allow_html=True)
            s_opts = [
                "Abdominal / Tummy Pain",
                "Yellow Eyes or Skin (Jaundice)",
                "Unexplained Weight Loss",
                "New Diabetes / High Sugar",
            ]
            selected_s = [s for s in s_opts if st.checkbox(s, value=(s in sym_rec["symptoms"]), key=f"sym_chk_{pid}_{s}")]
            s_notes = st.text_input(
                "Extra Note for Doctor",
                value=sym_rec.get("notes", ""),
                placeholder="e.g., appetite or weight change",
                key=f"sym_note_{pid}",
            )
            if st.button("📨 Send Update to Doctor", type="primary", use_container_width=True, key=f"sym_btn_{pid}"):
                save_patient_symptoms(pid, selected_s, s_notes)
                log_activity(pid, "Patient", "Submitted Pre-Visit Update", pid)
                st.success(f"Sent for {pid}! Only your doctor viewing {pid}'s chart will see this update.")

        with st.container(border=True):
            st.markdown("<div style='font-size:16px;font-weight:600;color:#DFE3E8;margin-bottom:10px;'>Daily Hydration &amp; Medication</div>", unsafe_allow_html=True)
            glasses = st.slider("Daily Water Intake (Glasses)", 0, 10, int(extras["water_glasses"]), key=f"water_{pid}")
            meds_done = st.checkbox("Prescribed Medications Taken Today", value=extras["meds_taken"], key=f"meds_{pid}")
            if st.button("✅ Save Daily Log", use_container_width=True, key=f"habit_{pid}"):
                update_patient_extras(pid, water_glasses=glasses, meds_taken=meds_done)
                st.success("Daily wellness log saved!")

    render_floating_chatbot(pat_ctx, is_patient=True)