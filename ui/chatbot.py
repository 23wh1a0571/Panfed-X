import json
import streamlit as st
from core.connectors import get_gemini_client


def clinical_assistant_reply(query: str, ctx: dict, is_patient: bool = False) -> str:
    pid = ctx.get("patient_id", "UNKNOWN")
    client = get_gemini_client()
    if client is not None:
        role_desc = (
            "empathetic hospital patient care helper explaining pancreatic scan results and nutrition plans in simple, reassuring language"
            if is_patient
            else "expert pancreatic surgical oncology and radiology clinical decision support assistant"
        )
        prompt = (
            f"You are an {role_desc} inside the PanFed-X Hospital Suite.\n"
            f"Strictly Isolated Record for Patient {pid} (JSON): {json.dumps(ctx, default=str)}\n\n"
            f"User Question: {query}\n"
            f"Respond concisely and accurately using ONLY Patient {pid}'s record above."
        )
        try:
            resp = client.models.generate_content(model="gemini-2.5-flash", contents=prompt)
            if resp and resp.text:
                return resp.text.strip()
        except Exception:
            pass

    if is_patient:
        return f"Patient **{pid}** Status: **{ctx.get('badge', 'Pending')}**. Ask about your nutrition plan, health schemes, or next visit."
    return f"Patient **{pid}**: **{ctx.get('badge', 'Awaiting Upload')}** ({ctx.get('diameter_mm', 0)} mm). Ask any clinical question about this case."


def render_floating_chatbot(ctx: dict, is_patient: bool = False):
    pid = ctx.get("patient_id", "DEFAULT")
    label = "💬 Care Helper" if is_patient else f"💬 Clinical AI ({pid})"
    key_name = f"chat_{'pat' if is_patient else 'doc'}_{pid}"

    if key_name not in st.session_state:
        welcome = (
            f"Hi ({pid})! Ask me anything about your doctor's report, nutrition plan, or next visit."
            if is_patient
            else f"Clinical AI Assistant scoped strictly to Patient {pid}. Ask about this patient's MRI or biomarkers."
        )
        st.session_state[key_name] = [{"role": "assistant", "content": welcome}]

    with st.popover(label):
        st.markdown(f"#### {'Patient Care Helper' if is_patient else f'Clinical AI — Patient {pid}'}")
        chat_box = st.container(height=275)
        for msg in st.session_state[key_name]:
            chat_box.chat_message(msg["role"]).write(msg["content"])

        if prompt := st.chat_input(f"Ask about {pid}...", key=f"input_{key_name}"):
            st.session_state[key_name].append({"role": "user", "content": prompt})
            ans = clinical_assistant_reply(prompt, ctx, is_patient=is_patient)
            st.session_state[key_name].append({"role": "assistant", "content": ans})
            st.rerun()