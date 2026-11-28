from datetime import datetime, date, timedelta
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st

from core.report_gen import generate_clinical_pdf
from core.db import save_clinical_report, get_patient_report, save_patient_symptoms, get_patient_symptoms
from core.connectors import (
    log_activity,
    fetch_live_fhir_and_history,
    match_similar_real_cases,
    get_registered_doctors,
    auto_assign_specialist,
    save_second_opinion,
    get_second_opinions,
    get_patient_extras,
    update_patient_extras,
)
from ui.styles import TIERS
from ui.ai_engine import (
    run_isolated_nii_pipeline,
    fuse_multimodal_risk,
    render_axial_viewer,
    build_risk_breakdown_chart,
    build_3d_cyst_mesh,
)
from ui.chatbot import render_floating_chatbot


def render_doctor_workstation(user: dict, all_reports: list):
    high_cnt = sum(1 for r in all_reports if r.get("risk_idx") == 2)

    with st.sidebar:
        st.markdown(f"""
        <div style='display:flex;align-items:center;gap:10px;padding-bottom:14px;border-bottom:1px solid #3F4850;margin-bottom:14px;'>
            <div class='brand-icon' style='width:36px;height:36px;font-size:18px;'>🩺</div>
            <div>
                <div class='brand-title' style='font-size:16px;'>PanFed-X</div>
                <div class='brand-sub'>Hospital Clinical AI</div>
            </div>
        </div>
        <div class='status-banner' style='padding:12px 14px;margin-bottom:16px;'>
            <div class='kicker' style='margin-bottom:2px;'>Clinician Profile</div>
            <div style='font-size:15px;font-weight:600;color:#DFE3E8;'>Dr. {user['full_name']}</div>
            <div style='font-family:"Source Code Pro",monospace;font-size:12px;color:#BFC7D2;margin-top:2px;'>{user['user_id']} • {user['department']}</div>
            <div style='font-size:12px;color:#89929B;margin-top:2px;'>{user['hospital']}</div>
        </div>
        """, unsafe_allow_html=True)

        st.markdown("<div class='kicker' style='padding-left:4px;'>CLINICAL WORKSPACE</div>", unsafe_allow_html=True)
        nav = st.radio(
            "Clinical Workspace",
            ["MRI & Explainable AI", "Registry & Follow-Ups", "Tumor Board & Referrals"],
            label_visibility="collapsed",
        )

        st.divider()
        c_cnt1, c_cnt2 = st.columns(2)
        c_cnt1.metric("Total Cases", len(all_reports))
        c_cnt2.metric("High-Risk", high_cnt)

        st.divider()
        if st.button("Sign Out", use_container_width=True):
            st.session_state["auth_user"] = None
            st.rerun()

    st.markdown(f"""
    <div class='top-bar'>
        <div>
            <p class='brand-title' style='font-size:22px;'>PanFed-X Clinician Workstation</p>
            <p class='brand-sub'>{user['hospital']} • {nav}</p>
        </div>
        <span class='live-badge'>✔ Dr. {user['full_name']}</span>
    </div>
    """, unsafe_allow_html=True)

    active_ctx = {"patient_id": "NONE", "badge": "Select Patient ID", "diameter_mm": 0, "cyst_vol_cm3": 0}

    # VIEW 1: MRI & EXPLAINABLE AI
    if nav == "MRI & Explainable AI":
        with st.container(border=True):
            top_c1, top_c2, top_c3, top_c4 = st.columns([0.9, 1.8, 1.0, 1.3])
            raw_pid = top_c1.text_input("Active Patient ID", value="P009", key="active_doc_pid")
            patient_id = raw_pid.strip().upper() or "P009"

            ehr = fetch_live_fhir_and_history(patient_id, all_reports)
            top_c2.markdown(
                f"<div style='padding-top:6px;'>"
                f"<div style='font-size:16px;font-weight:600;color:#DFE3E8;'>{ehr['name']} ({ehr['age']}{ehr['sex']})</div>"
                f"<div style='font-family:\"Source Code Pro\",monospace;font-size:12.5px;color:#BFC7D2;margin-top:4px;'>"
                f"CA 19-9: {ehr['ca199']} U/mL • CEA: {ehr['cea']} ng/mL • HbA1c: {ehr['hba1c']}% • Prior: {ehr['prior_diam_mm']} mm"
                f"</div></div>",
                unsafe_allow_html=True,
            )

            with top_c3:
                st.markdown("<div style='height:26px;'></div>", unsafe_allow_html=True)
                with st.popover("🧪 Lab & Signs", use_container_width=True):
                    o1, o2, o3 = st.columns(3)
                    ca199 = o1.number_input("CA 19-9 (U/mL)", 0.0, 5000.0, float(ehr["ca199"]), key=f"ca199_{patient_id}")
                    cea = o2.number_input("CEA (ng/mL)", 0.0, 500.0, float(ehr["cea"]), key=f"cea_{patient_id}")
                    hba1c = o3.number_input("HbA1c (%)", 3.5, 15.0, float(ehr["hba1c"]), key=f"hba1c_{patient_id}")
                    o4, o5 = st.columns(2)
                    family_hx = o4.checkbox("Family History", value=bool(ehr["family_hx"]), key=f"fam_{patient_id}")
                    smoking_hx = o5.checkbox("Smoking / Pancreatitis", value=bool(ehr["smoking_hx"]), key=f"smk_{patient_id}")
                    sign_jaundice = st.checkbox("Obstructive Jaundice", value=False, key=f"jaund_{patient_id}")
                    sign_mpd = st.checkbox("Main Pancreatic Duct >= 10 mm", value=False, key=f"mpd_{patient_id}")
                    sign_nodule = st.checkbox("Enhancing Mural Nodule >= 5 mm", value=False, key=f"nod_{patient_id}")

            nii_file = top_c4.file_uploader("Upload 3D MRI (.nii / .nii.gz)", type=["nii", "gz"], key=f"mri_uploader_{patient_id}")

            clinical_signs = [
                lbl for lbl, active in [
                    ("Obstructive Jaundice", sign_jaundice),
                    ("MPD >= 10 mm", sign_mpd),
                    ("Mural Nodule >= 5 mm", sign_nodule),
                ] if active
            ]

        valid_current = nii_file is not None and nii_file.name.lower().endswith((".nii", ".nii.gz"))
        if nii_file is not None and not valid_current:
            st.error("Invalid file format. Only `.nii` or `.nii.gz` NIfTI MRI volumes are accepted.")

        pat_sym = get_patient_symptoms(patient_id)
        has_sym = pat_sym["symptoms"] not in ("None reported", "None reported yet")
        has_note = bool(pat_sym.get("notes", "").strip())

        if has_sym or has_note:
            with st.expander(f"📋 Patient {patient_id} Pre-Visit Symptom / Note Update", expanded=True):
                sc1, sc2 = st.columns([2.4, 0.8])
                with sc1:
                    if has_sym:
                        st.write(f"**Reported Symptoms:** {pat_sym['symptoms']}")
                    if has_note:
                        st.write(f"**Patient Note:** {pat_sym['notes']}")
                with sc2:
                    if st.button("Mark as Reviewed", key=f"ack_sym_{patient_id}", use_container_width=True):
                        save_patient_symptoms(patient_id, [], "")
                        log_activity(user["user_id"], "Doctor", "Acknowledged Patient Update", patient_id)
                        st.rerun()

        if not valid_current:
            st.info(f"⬆️ Upload a `.nii` or `.nii.gz` 3D MRI scan for **{patient_id}** in the top bar to launch Explainable AI analysis.")
            active_ctx = {"patient_id": patient_id, "badge": "Awaiting MRI Upload", "diameter_mm": 0, "cyst_vol_cm3": 0, "notes": pat_sym.get("notes", "")}
        else:
            with st.spinner(f"Running 3D DenseNet-121 & Grad-CAM analysis for {patient_id}..."):
                roi_np, roi_mask, heatmap_3d, img_probs, morph, prep_meta, extra_m, audit_steps = run_isolated_nii_pipeline(
                    patient_id, nii_file.getvalue(), nii_file.name
                )

            if extra_m["is_blurry"]:
                st.warning(f"⚠️ **Low Image Sharpness / Motion Blur Detected** (Sharpness: {extra_m['sharpness']}, SNR: {extra_m['snr']}).")

            effective_prior_diam = float(ehr["prior_diam_mm"])
            days_elapsed = 180
            if ehr.get("prior_scan_date"):
                try:
                    days_elapsed = max(30, (date.today() - date.fromisoformat(ehr["prior_scan_date"])).days)
                except ValueError:
                    days_elapsed = 180
            years_elapsed = days_elapsed / 365.0
            eff_diam = extra_m["filtered_diam"]
            growth_rate = round(max(0.0, (eff_diam - effective_prior_diam) / years_elapsed), 1) if effective_prior_diam > 0 and eff_diam > 0 else 0.0

            fused_probs, pred_idx, fusion_notes, contributions, conf_tier, plain_reason, mri_only_badge, lab_score = fuse_multimodal_risk(
                img_probs, ca199, cea, growth_rate, eff_diam, extra_m["wall_status"], hba1c, family_hx, smoking_hx, clinical_signs
            )
            tier = TIERS[pred_idx]
            best_z = int(extra_m["best_z"])
            pdf_snapshot_fig = render_axial_viewer(roi_np, roi_mask, heatmap_3d, best_z)

            col_left, col_right = st.columns([7, 5])

            with col_left:
                with st.container(border=True):
                    vh1, vh2 = st.columns([1.1, 1.5])
                    vh1.markdown(f"**Explainable AI Viewer** &nbsp; <span style='font-family:\"Source Code Pro\",monospace;color:#93CCFF;'>Slice Z = {best_z}</span>", unsafe_allow_html=True)
                    view_mode = vh2.radio(
                        "Viewer Mode",
                        ["Axial + Attention", "3-Plane", "3D Mesh"],
                        horizontal=True,
                        label_visibility="collapsed",
                        key=f"view_mode_{patient_id}",
                    )

                    if view_mode == "Axial + Attention":
                        c_s1, c_s2, c_s3 = st.columns([1.3, 1.1, 0.8])
                        z_idx = c_s1.slider("Axial Slice Z", 0, 63, best_z, key=f"z_sl_{patient_id}")
                        alpha_val = c_s2.slider("Glow Opacity", 0.1, 0.9, 0.58, 0.05, key=f"al_{patient_id}")
                        zoom_crop = c_s3.checkbox("2x ROI Zoom", value=False, key=f"zm_{patient_id}")

                        with st.expander("📏 Interactive 2-Point Cyst Caliper Ruler"):
                            rc1, rc2, rc3, rc4 = st.columns(4)
                            rx1 = rc1.number_input("X1 (px)", 0, 127, 50, key=f"rx1_{patient_id}")
                            ry1 = rc2.number_input("Y1 (px)", 0, 127, 64, key=f"ry1_{patient_id}")
                            rx2 = rc3.number_input("X2 (px)", 0, 127, 74, key=f"rx2_{patient_id}")
                            ry2 = rc4.number_input("Y2 (px)", 0, 127, 64, key=f"ry2_{patient_id}")
                            caliper_mm = float(np.hypot(rx2 - rx1, ry2 - ry1) * 1.15)
                            st.caption(f"Measured Caliper Distance: **{caliper_mm:.1f} mm**")
                        ruler_data = ((rx1, ry1), (rx2, ry2), caliper_mm) if not zoom_crop else None

                        fig_ui = render_axial_viewer(roi_np, roi_mask, heatmap_3d, z_idx, heat_alpha=alpha_val, zoom_crop=zoom_crop, ruler_pts=ruler_data)
                        st.pyplot(fig_ui)

                    elif view_mode == "3-Plane":
                        z_idx = st.slider("Axial Slice Z", 0, 63, best_z, key=f"z_3p_{patient_id}")
                        plt.style.use("dark_background")
                        fig_ui, (ax_a, ax_c, ax_s) = plt.subplots(1, 3, figsize=(9.6, 3.6), facecolor="#1C2024")
                        ax_a.imshow(roi_np[z_idx], cmap="gray")
                        ax_a.set_title(f"Axial (Z={z_idx})", fontsize=9)
                        ax_a.axis("off")
                        ax_c.imshow(roi_np[:, 64, :], cmap="gray", aspect="auto")
                        ax_c.axhline(z_idx, color="#93CCFF", lw=1.2)
                        ax_c.set_title("Coronal (Y=64)", fontsize=9)
                        ax_c.axis("off")
                        ax_s.imshow(roi_np[:, :, 64], cmap="gray", aspect="auto")
                        ax_s.axhline(z_idx, color="#93CCFF", lw=1.2)
                        ax_s.set_title("Sagittal (X=64)", fontsize=9)
                        ax_s.axis("off")
                        plt.tight_layout()
                        st.pyplot(fig_ui)

                    else:
                        st.plotly_chart(build_3d_cyst_mesh(roi_mask, heatmap_3d), use_container_width=True)

                    with st.expander(f"Explainable AI Audit Trail & Similar Cases ({patient_id})"):
                        sim_cases = match_similar_real_cases(eff_diam, ca199, all_reports)
                        if not sim_cases:
                            st.caption("No prior saved cases in database yet.")
                        else:
                            for sc in sim_cases:
                                st.write(f"- `{sc.get('patient_id')}` ({sc.get('diameter_mm')} mm, CA 19-9: {sc.get('ca199')}) → **{sc.get('badge')}**")
                        st.divider()
                        for step in audit_steps:
                            st.caption(step)

            with col_right:
                bg_card = "#93000A" if pred_idx == 2 else ("#451A03" if pred_idx == 1 else "#064E3B")
                fg_card = "#FFDAD6" if pred_idx == 2 else ("#FDE68A" if pred_idx == 1 else "#A7F3D0")
                st.markdown(
                    f"<div style='background-color:{bg_card};color:{fg_card};border:1px solid {tier['color']};border-radius:12px;padding:18px;margin-bottom:14px;'>"
                    f"<div style='font-size:11.5px;font-weight:600;text-transform:uppercase;letter-spacing:0.4px;'>Patient {patient_id} • {conf_tier} ({fused_probs[pred_idx]*100:.1f}%)</div>"
                    f"<div style='font-family:\"Red Hat Display\",sans-serif;font-size:20px;font-weight:700;margin:4px 0;'>{tier['badge']}</div>"
                    f"<div style='font-size:13.5px;line-height:1.45;'>{plain_reason}</div>"
                    f"<div style='border-top:1px solid {tier['color']};margin-top:10px;padding-top:8px;font-size:12px;'>"
                    f"<div><b>Anatomy:</b> {extra_m['location']} • {extra_m['wall_status']}</div>"
                    f"<div><b>Protocol:</b> {tier['action']}</div>"
                    f"</div></div>",
                    unsafe_allow_html=True,
                )

                m1, m2, m3 = st.columns(3)
                m1.metric("Cyst Size", f"{eff_diam} mm")
                m2.metric("Volume", f"{extra_m['filtered_vol_ml']} mL")
                m3.metric("Lab Score", f"{lab_score} / 100")

                st.plotly_chart(build_risk_breakdown_chart(contributions), use_container_width=True)

                with st.container(border=True):
                    default_dt = date.today() + timedelta(days=30 if pred_idx == 2 else 180)
                    f_date = st.date_input("Follow-Up Appointment Date", value=default_dt, key=f"fdate_{patient_id}")
                    f_slot = st.radio(
                        "Time Slot",
                        ["09:30", "11:00", "14:30", "16:00"],
                        index=1,
                        horizontal=True,
                        key=f"fslot_{patient_id}",
                    )
                    st.caption(f"Scheduled Visit: **{f_date.strftime('%b %d, %Y')} • {f_slot}**")

                    hold_release = st.checkbox(
                        "Hold Patient Portal Visibility until consultation",
                        value=False,
                        key=f"hold_{patient_id}",
                    )

                    b1, b2 = st.columns(2)
                    if b1.button("Send to Portal", type="primary", use_container_width=True, key=f"save_{patient_id}"):
                        save_clinical_report({
                            "patient_id": patient_id, "doctor_id": user["user_id"], "doctor_name": user["full_name"],
                            "hospital": user["hospital"], "risk_idx": pred_idx, "badge": tier["badge"],
                            "summary": tier["summary"], "action": tier["action"], "patient_msg": tier["patient_msg"],
                            "diameter_mm": eff_diam, "prior_diameter_mm": effective_prior_diam, "growth_rate_mm_yr": growth_rate,
                            "cyst_vol_cm3": extra_m["filtered_vol_cm3"], "ca199": ca199, "cea": cea,
                            "followup_date": f"{f_date} ({f_slot})", "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M"),
                        })
                        update_patient_extras(patient_id, release_approved=(not hold_release))
                        log_activity(user["user_id"], "Doctor", f"Sent Report to Patient (Hold={hold_release})", patient_id)
                        if hold_release:
                            st.warning(f"Report saved for {patient_id} and held from patient portal until unlocked.")
                        else:
                            st.success(f"✅ Report & Nutrition Plan sent to Patient {patient_id}!")

                    morph_export = {**morph, "max_diameter_mm": eff_diam, "cyst_vol_cm3": extra_m["filtered_vol_cm3"], "kyoto_flag": eff_diam >= 30.0}
                    pdf_bytes = generate_clinical_pdf(
                        patient_info={
                            "patient_id": patient_id, "age": ehr["age"], "sex": ehr["sex"], "ca199": ca199,
                            "cea": cea, "amylase": ehr["amylase"], "hospital": user["hospital"],
                            "role": user["department"], "modality_mode": prep_meta.get("modality_mode", "3D MRI"),
                        },
                        morphometrics=morph_export,
                        risk_label=tier["badge"],
                        probs=fused_probs,
                        recommendation=f"{tier['action']} (Follow-up: {f_date} at {f_slot})",
                        clinician_notes=f"{plain_reason} Location: {extra_m['location']}. Verified by Dr. {user['full_name']}.",
                        snapshot_fig=pdf_snapshot_fig,
                    )
                    b2.download_button("📄 Doctor PDF", pdf_bytes, f"PanFedX_{patient_id}.pdf", "application/pdf", use_container_width=True)

            active_ctx = {
                "patient_id": patient_id, "diameter_mm": eff_diam, "cyst_vol_cm3": extra_m["filtered_vol_cm3"],
                "growth_rate": growth_rate, "badge": tier["badge"], "summary": tier["summary"],
                "action": tier["action"], "symptoms": pat_sym["symptoms"], "notes": pat_sym.get("notes", ""),
                "ca199": ca199, "cea": cea, "location": extra_m["location"], "followup_date": f"{f_date} ({f_slot})",
            }

    # VIEW 2: REGISTRY & FOLLOW-UPS
    elif nav == "Registry & Follow-Ups":
        with st.container(border=True):
            f1, f2, f3 = st.columns([1.4, 1.2, 0.9])
            search_q = f1.text_input("Search Patient or Doctor", placeholder="Search ID (e.g., P009)", key="reg_search_q")
            risk_filter = f2.selectbox(
                "Filter by Risk Tier",
                ["All Risk Tiers", "HIGH RISK - SPECIALIST REVIEW", "LOW RISK - ROUTINE WATCH", "NO RISK - ALL CLEAR"],
                key="reg_risk_filter",
            )

            filtered_reps = list(all_reports)
            if search_q.strip():
                q_low = search_q.strip().lower()
                filtered_reps = [
                    r for r in filtered_reps
                    if q_low in str(r.get("patient_id", "")).lower() or q_low in str(r.get("doctor_name", "")).lower()
                ]
            if risk_filter != "All Risk Tiers":
                filtered_reps = [r for r in filtered_reps if r.get("badge") == risk_filter]

            with f3:
                st.markdown("<div style='height:28px;'></div>", unsafe_allow_html=True)
                export_bytes = pd.DataFrame(filtered_reps).to_csv(index=False).encode("utf-8") if filtered_reps else b""
                st.download_button(
                    "📥 Export Registry (CSV)",
                    export_bytes,
                    file_name=f"Patient_Registry_{date.today()}.csv",
                    mime="text/csv",
                    disabled=(len(filtered_reps) == 0),
                    use_container_width=True,
                )

            if not filtered_reps:
                st.info("No saved patient reports match your filter criteria yet.")
            else:
                today_iso = str(date.today())
                rows_html = []
                for r in filtered_reps:
                    pid_val = str(r.get("patient_id", ""))
                    badge_val = str(r.get("badge", ""))
                    diam_val = f"{r.get('diameter_mm', 0)} mm"
                    ca_val = f"{r.get('ca199', 0)} U/mL"
                    fup_raw = str(r.get("followup_date", ""))
                    fup_date_only = fup_raw[:10]

                    if "HIGH" in badge_val:
                        risk_pill = "<span style='padding:3px 10px;border-radius:9999px;background:#93000A;color:#FFDAD6;font-size:11px;font-weight:600;'>HIGH RISK</span>"
                    elif "LOW" in badge_val:
                        risk_pill = "<span style='padding:3px 10px;border-radius:9999px;background:#D07D1C;color:#210E00;font-size:11px;font-weight:600;'>LOW RISK</span>"
                    else:
                        risk_pill = "<span style='padding:3px 10px;border-radius:9999px;background:#064E3B;color:#A7F3D0;font-size:11px;font-weight:600;'>NO RISK</span>"

                    p_ext = get_patient_extras(pid_val)
                    if fup_date_only and fup_date_only < today_iso:
                        status_html = "<span style='color:#FFB4AB;font-weight:600;font-size:12px;'>Overdue</span>"
                    elif not p_ext.get("release_approved", True):
                        status_html = "<span style='color:#FFB875;font-weight:600;font-size:12px;'>Held for Review</span>"
                    else:
                        status_html = "<span style='color:#34D399;font-weight:600;font-size:12px;'>Released</span>"

                    rows_html.append(
                        f"<tr style='background:#181C20;border-bottom:1px solid #3F4850;'>"
                        f"<td style='padding:10px 14px;font-family:\"Source Code Pro\",monospace;color:#93CCFF;font-size:13px;'>{pid_val}</td>"
                        f"<td style='padding:10px 14px;'>{risk_pill}</td>"
                        f"<td style='padding:10px 14px;font-family:\"Source Code Pro\",monospace;font-size:13px;'>{diam_val}</td>"
                        f"<td style='padding:10px 14px;font-family:\"Source Code Pro\",monospace;font-size:13px;'>{ca_val}</td>"
                        f"<td style='padding:10px 14px;font-family:\"Source Code Pro\",monospace;font-size:13px;'>{fup_date_only}</td>"
                        f"<td style='padding:10px 14px;'>{status_html}</td>"
                        f"</tr>"
                    )

                table_html = (
                    "<div style='overflow-x:auto;border:1px solid #3F4850;border-radius:8px;margin-top:8px;margin-bottom:16px;'>"
                    "<table style='width:100%;border-collapse:collapse;text-align:left;'>"
                    "<thead><tr style='background:#0A0F13;border-bottom:1px solid #3F4850;color:#BFC7D2;font-size:12px;'>"
                    "<th style='padding:10px 14px;'>Patient ID</th>"
                    "<th style='padding:10px 14px;'>Risk Tier</th>"
                    "<th style='padding:10px 14px;'>Cyst Size</th>"
                    "<th style='padding:10px 14px;'>CA 19-9</th>"
                    "<th style='padding:10px 14px;'>Follow-Up</th>"
                    "<th style='padding:10px 14px;'>Portal Status</th>"
                    "</tr></thead>"
                    f"<tbody>{''.join(rows_html)}</tbody>"
                    "</table></div>"
                )
                st.markdown(table_html, unsafe_allow_html=True)

            rel_c1, rel_c2, rel_c3 = st.columns([0.9, 1.3, 1.0])
            unlock_pid = rel_c1.text_input("Patient ID to Release", value="P009", key="unlock_pid_reg").strip().upper()
            with rel_c3:
                st.markdown("<div style='height:28px;'></div>", unsafe_allow_html=True)
                if st.button("🔓 Release Report to Portal", type="primary", use_container_width=True, key="btn_release_reg"):
                    update_patient_extras(unlock_pid, release_approved=True)
                    log_activity(user["user_id"], "Doctor", "Released Report to Patient Portal", unlock_pid)
                    st.success(f"Report for {unlock_pid} is now unlocked and visible in the Patient Portal!")
                    st.rerun()

        today_iso = str(date.today())
        upcoming = [r for r in all_reports if str(r.get("followup_date", ""))[:10] >= today_iso]
        overdue = [r for r in all_reports if str(r.get("followup_date", ""))[:10] < today_iso]

        c_up, c_ov = st.columns(2)
        with c_up:
            with st.container(border=True):
                st.markdown(
                    f"<div style='display:flex;justify-content:space-between;align-items:center;margin-bottom:12px;'>"
                    f"<span style='font-size:16px;font-weight:600;color:#DFE3E8;'>Upcoming Follow-Ups</span>"
                    f"<span style='font-family:\"Source Code Pro\",monospace;font-size:13px;color:#93CCFF;'>{len(upcoming)} Scheduled</span>"
                    f"</div>",
                    unsafe_allow_html=True,
                )
                if not upcoming:
                    st.caption("No upcoming appointments scheduled.")
                else:
                    for r in upcoming:
                        st.markdown(
                            f"<div style='display:flex;justify-content:space-between;align-items:center;padding:10px 12px;margin-bottom:8px;border-radius:8px;background:#181C20;border:1px solid #3F4850;font-family:\"Source Code Pro\",monospace;font-size:13px;'>"
                            f"<span style='color:#DFE3E8;'>{r.get('patient_id')} • {str(r.get('badge', '')).split(' - ')[0]}</span>"
                            f"<span style='color:#93CCFF;'>{str(r.get('followup_date', ''))[:10]}</span>"
                            f"</div>",
                            unsafe_allow_html=True,
                        )

        with c_ov:
            with st.container(border=True):
                st.markdown(
                    f"<div style='display:flex;justify-content:space-between;align-items:center;margin-bottom:12px;'>"
                    f"<span style='font-size:16px;font-weight:600;color:#DFE3E8;'>Overdue Follow-Up Reminders</span>"
                    f"<span style='font-family:\"Source Code Pro\",monospace;font-size:13px;color:#FFB4AB;'>{len(overdue)} Overdue</span>"
                    f"</div>",
                    unsafe_allow_html=True,
                )
                if not overdue:
                    st.success("Zero overdue follow-up scans!")
                else:
                    for r in overdue:
                        st.markdown(
                            f"<div style='display:flex;justify-content:space-between;align-items:center;padding:10px 12px;margin-bottom:8px;border-radius:8px;background:#93000A;color:#FFDAD6;border:1px solid #FFB4AB;font-family:\"Source Code Pro\",monospace;font-size:13px;'>"
                            f"<span>{r.get('patient_id')} • Cyst ({r.get('diameter_mm', 0)} mm)</span>"
                            f"<span>Due {str(r.get('followup_date', ''))[:10]}</span>"
                            f"</div>",
                            unsafe_allow_html=True,
                        )

    # VIEW 3: TUMOR BOARD & REFERRALS
    else:
        with st.container(border=True):
            tb_top1, tb_top2 = st.columns([0.9, 2.5])
            tb_pid = tb_top1.text_input("Case Patient ID", value="P009", key="tb_pid_input").strip().upper() or "P009"
            recommended_doc = auto_assign_specialist(all_reports)
            with tb_top2:
                st.markdown("<div style='height:26px;'></div>", unsafe_allow_html=True)
                st.markdown(
                    f"<div style='background:#2D4C66;color:#9DBCDA;border:1px solid #93CCFF;border-radius:8px;padding:10px 14px;font-size:13.5px;'>"
                    f"⚖️ <b>Auto-Balanced Specialist:</b> {recommended_doc['name']} ({recommended_doc['dept']} — {recommended_doc['active_cases']} active cases)"
                    f"</div>",
                    unsafe_allow_html=True,
                )

        reg_docs = get_registered_doctors()
        doc_names = [d["name"] for d in reg_docs] if reg_docs else [user["full_name"], "On-Call Surgical Oncologist"]

        col_tb1, col_tb2 = st.columns([7, 5])

        with col_tb1:
            with st.container(border=True):
                st.markdown("<div style='font-size:16px;font-weight:600;color:#DFE3E8;margin-bottom:10px;'>Multidisciplinary Second Opinion</div>", unsafe_allow_html=True)
                assign_doc = st.selectbox("Assign Specialist", doc_names, key=f"assign_{tb_pid}")
                tb_note = st.text_area(
                    "Tumor Board Clinical Note",
                    placeholder="Enter EUS-FNA recommendation, vascular involvement, or staging notes...",
                    height=115,
                    key=f"tb_note_{tb_pid}",
                )
                if st.button("➕ Post Tumor Board Note", type="primary", key=f"tb_btn_{tb_pid}"):
                    if tb_note.strip():
                        save_second_opinion(tb_pid, user["full_name"], user["department"], assign_doc, tb_note.strip())
                        log_activity(user["user_id"], "Doctor", f"Posted Tumor Board Note (Assigned: {assign_doc})", tb_pid)
                        st.success(f"Second-opinion note saved for {tb_pid}!")
                        st.rerun()

                notes_df = get_second_opinions(tb_pid)
                st.markdown(f"<div style='border-top:1px solid #3F4850;margin-top:14px;padding-top:12px;font-size:12px;font-weight:600;color:#BFC7D2;'>Recent Case Notes ({tb_pid})</div>", unsafe_allow_html=True)
                if notes_df.empty:
                    st.caption(f"No tumor board notes recorded for {tb_pid} yet.")
                else:
                    for _, nrow in notes_df.iterrows():
                        author_str = str(nrow.get("author", user["full_name"]))
                        target_str = str(nrow.get("assigned_to", assign_doc))
                        ts_str = str(nrow.get("timestamp", ""))[:10]
                        body_str = str(nrow.get("note", ""))
                        st.markdown(
                            f"<div style='background:#181C20;border:1px solid #3F4850;border-radius:8px;padding:12px 14px;margin-top:8px;'>"
                            f"<div style='display:flex;justify-content:space-between;font-family:\"Source Code Pro\",monospace;font-size:12px;color:#93CCFF;margin-bottom:4px;'>"
                            f"<span>{author_str} → {target_str}</span><span>{ts_str}</span>"
                            f"</div>"
                            f"<div style='font-size:13px;color:#BFC7D2;line-height:1.45;'>{body_str}</div>"
                            f"</div>",
                            unsafe_allow_html=True,
                        )

        with col_tb2:
            with st.container(border=True):
                st.markdown("<div style='font-size:16px;font-weight:600;color:#DFE3E8;margin-bottom:10px;'>Auto-Drafted Referral Letter</div>", unsafe_allow_html=True)
                ehr_tb = fetch_live_fhir_and_history(tb_pid, all_reports)
                rep_tb = get_patient_report(tb_pid)
                diam_str = f"{rep_tb['diameter_mm']} mm" if rep_tb else "Pending MRI"
                risk_str = rep_tb["badge"] if rep_tb else "High-Risk Evaluation"

                referral_txt = (
                    f"URGENT ONCOLOGY REFERRAL LETTER\n"
                    f"Date: {date.today()}\n"
                    f"From: Dr. {user['full_name']} ({user['hospital']})\n"
                    f"To: {assign_doc}, Surgical Oncology\n"
                    f"Patient: {ehr_tb['name']} (ID: {tb_pid})\n\n"
                    f"Summary: 3D MRI pancreas segmentation identified a {diam_str} lesion categorized as {risk_str}.\n"
                    f"Labs: CA 19-9 = {ehr_tb['ca199']} U/mL, CEA = {ehr_tb['cea']} ng/mL, HbA1c = {ehr_tb['hba1c']}%.\n"
                    f"Kindly evaluate for EUS-FNA and tumor board management."
                )
                st.text_area("Referral Letter Preview", referral_txt, height=245, label_visibility="collapsed", key=f"ref_txt_{tb_pid}")
                st.download_button(
                    "📥 Download Referral Letter (.txt)",
                    referral_txt.encode("utf-8"),
                    f"Referral_{tb_pid}.txt",
                    use_container_width=True,
                )

        active_ctx = {"patient_id": tb_pid, "badge": risk_str, "diameter_mm": rep_tb["diameter_mm"] if rep_tb else 0, "cyst_vol_cm3": 0}

    render_floating_chatbot(active_ctx, is_patient=False)