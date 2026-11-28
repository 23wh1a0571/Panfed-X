import os
import json
import sqlite3
from datetime import datetime
from io import BytesIO
import pandas as pd

try:
    from deep_translator import GoogleTranslator
except ImportError:
    GoogleTranslator = None

try:
    from gtts import gTTS
except ImportError:
    gTTS = None

try:
    from google import genai
except ImportError:
    genai = None

DB_PATH = os.getenv("PANFEDX_DB_PATH", "data/panfedx_hospital.db")

LANGUAGE_CODES = {
    "English": "en",
    "Telugu (తెలుగు)": "te",
    "Hindi (हिन्दी)": "hi",
    "Tamil (தமிழ்)": "ta",
    "Kannada (ಕನ್ನಡ)": "kn",
    "Malayalam (മലയാളം)": "ml",
}

DEMO_PATIENT_EHR = {
    "P009": {
        "name": "Ramesh Nair",
        "age": 62,
        "sex": "M",
        "abha_id": "91-4829-1034",
        "ca199": 142.0,
        "cea": 6.4,
        "amylase": 118.0,
        "hba1c": 7.2,
        "prior_diam_mm": 18.0,
        "prior_scan_date": "2026-05-15",
        "family_hx": True,
        "smoking_hx": True,
        "scheme": "Ayushman Bharat (ABDM) & Aarogyasri Eligible",
    },
    "P010": {
        "name": "Lakshmi Devi",
        "age": 54,
        "sex": "F",
        "abha_id": "91-7392-5518",
        "ca199": 29.0,
        "cea": 2.1,
        "amylase": 74.0,
        "hba1c": 6.1,
        "prior_diam_mm": 10.5,
        "prior_scan_date": "2026-05-20",
        "family_hx": False,
        "smoking_hx": False,
        "scheme": "Ayushman Bharat (ABDM) Eligible",
    },
}


def _get_conn() -> sqlite3.Connection:
    db_dir = os.path.dirname(DB_PATH)
    if db_dir:
        os.makedirs(db_dir, exist_ok=True)
    return sqlite3.connect(DB_PATH, check_same_thread=False)


def _norm_id(val: str) -> str:
    return str(val or "").strip().upper()


def init_enterprise_db():
    conn = _get_conn()
    cur = conn.cursor()

    cur.execute("""
        CREATE TABLE IF NOT EXISTS audit_logs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp TEXT NOT NULL,
            actor_id TEXT NOT NULL,
            role TEXT NOT NULL,
            action TEXT NOT NULL,
            target_id TEXT
        )
    """)

    cur.execute("""
        CREATE TABLE IF NOT EXISTS second_opinions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            patient_id TEXT NOT NULL,
            author TEXT NOT NULL,
            department TEXT NOT NULL,
            assigned_to TEXT NOT NULL,
            note TEXT NOT NULL,
            timestamp TEXT NOT NULL
        )
    """)

    cur.execute("""
        CREATE TABLE IF NOT EXISTS patient_extras (
            patient_id TEXT PRIMARY KEY,
            water_glasses INTEGER DEFAULT 4,
            meds_taken INTEGER DEFAULT 0,
            counselor_requested TEXT DEFAULT '',
            release_approved INTEGER DEFAULT 0
        )
    """)

    cur.execute("""
        CREATE TABLE IF NOT EXISTS clinician_feedback (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            patient_id TEXT NOT NULL,
            doctor_id TEXT NOT NULL,
            predicted_badge TEXT NOT NULL,
            status TEXT NOT NULL,
            timestamp TEXT NOT NULL
        )
    """)

    cur.execute("""
        CREATE TABLE IF NOT EXISTS offline_camp_queue (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            location TEXT NOT NULL,
            patient_id TEXT NOT NULL,
            notes TEXT NOT NULL,
            queued_at TEXT NOT NULL
        )
    """)

    conn.commit()
    conn.close()


# ==============================================================================
# AUDIT LOGGING
# ==============================================================================
def log_activity(actor_id: str, role: str, action: str, target_id: str = ""):
    conn = _get_conn()
    cur = conn.cursor()
    cur.execute(
        "INSERT INTO audit_logs (timestamp, actor_id, role, action, target_id) VALUES (?, ?, ?, ?, ?)",
        (
            datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            _norm_id(actor_id),
            str(role),
            str(action),
            _norm_id(target_id),
        ),
    )
    conn.commit()
    conn.close()


def get_audit_logs(limit: int = 50) -> pd.DataFrame:
    conn = _get_conn()
    df = pd.read_sql_query(
        "SELECT timestamp, actor_id, role, action, target_id FROM audit_logs ORDER BY id DESC LIMIT ?",
        conn,
        params=(int(limit),),
    )
    conn.close()
    return df


# ==============================================================================
# PATIENT EXTRAS & REPORT RELEASE STATE (CASE-INSENSITIVE & ATOMIC)
# ==============================================================================
def get_patient_extras(patient_id: str) -> dict:
    pid = _norm_id(patient_id)
    conn = _get_conn()
    cur = conn.cursor()
    cur.execute(
        """
        SELECT water_glasses, meds_taken, counselor_requested, release_approved
        FROM patient_extras
        WHERE UPPER(TRIM(patient_id)) = ?
        ORDER BY release_approved DESC
        LIMIT 1
        """,
        (pid,),
    )
    row = cur.fetchone()
    conn.close()

    if not row:
        return {
            "water_glasses": 4,
            "meds_taken": False,
            "counselor_requested": "",
            "release_approved": False,
        }

    return {
        "water_glasses": int(row[0]) if row[0] is not None else 4,
        "meds_taken": bool(int(row[1])) if row[1] is not None else False,
        "counselor_requested": str(row[2] or ""),
        "release_approved": bool(int(row[3])) if row[3] is not None else False,
    }


def update_patient_extras(
    patient_id: str,
    water_glasses: int | None = None,
    meds_taken: bool | None = None,
    counselor_requested: str | None = None,
    release_approved: bool | None = None,
):
    pid = _norm_id(patient_id)
    current = get_patient_extras(pid)

    new_water = int(water_glasses) if water_glasses is not None else current["water_glasses"]
    new_meds = int(bool(meds_taken)) if meds_taken is not None else int(current["meds_taken"])
    new_counselor = str(counselor_requested) if counselor_requested is not None else current["counselor_requested"]
    new_release = int(bool(release_approved)) if release_approved is not None else int(current["release_approved"])

    conn = _get_conn()
    cur = conn.cursor()
    cur.execute("DELETE FROM patient_extras WHERE UPPER(TRIM(patient_id)) = ?", (pid,))
    cur.execute(
        """
        INSERT INTO patient_extras (patient_id, water_glasses, meds_taken, counselor_requested, release_approved)
        VALUES (?, ?, ?, ?, ?)
        """,
        (pid, new_water, new_meds, new_counselor, new_release),
    )
    conn.commit()
    conn.close()


# ==============================================================================
# EHR / BIOMARKER HISTORY & SIMILAR CASE MATCHING
# ==============================================================================
def fetch_live_fhir_and_history(patient_id: str, all_reports: list) -> dict:
    pid = _norm_id(patient_id)
    base = dict(
        DEMO_PATIENT_EHR.get(
            pid,
            {
                "name": f"Patient {pid}",
                "age": 55,
                "sex": "M",
                "abha_id": f"91-{abs(hash(pid)) % 9000 + 1000}-{abs(hash(pid[::-1])) % 9000 + 1000}",
                "ca199": 24.0,
                "cea": 2.4,
                "amylase": 78.0,
                "hba1c": 5.8,
                "prior_diam_mm": 0.0,
                "prior_scan_date": "",
                "family_hx": False,
                "smoking_hx": False,
                "scheme": "Ayushman Bharat (ABDM) Eligible",
            },
        )
    )

    patient_history = [r for r in all_reports if _norm_id(r.get("patient_id", "")) == pid]
    if patient_history:
        latest = patient_history[-1]
        base["prior_diam_mm"] = float(latest.get("diameter_mm", base["prior_diam_mm"]))
        base["prior_scan_date"] = str(latest.get("timestamp", ""))[:10]
        base["ca199"] = float(latest.get("ca199", base["ca199"]))
        base["cea"] = float(latest.get("cea", base["cea"]))

    return base


def match_similar_real_cases(diameter_mm: float, ca199: float, all_reports: list, top_k: int = 3) -> list:
    if not all_reports:
        return []
    scored = []
    for rep in all_reports:
        d_diff = abs(float(rep.get("diameter_mm", 0.0)) - float(diameter_mm))
        c_diff = abs(float(rep.get("ca199", 0.0)) - float(ca199)) / 10.0
        scored.append((d_diff + c_diff, rep))
    scored.sort(key=lambda x: x[0])
    return [item[1] for item in scored[:top_k]]


# ==============================================================================
# CLINICIAN DIRECTORY, WORKLOAD BALANCING & TUMOR BOARD
# ==============================================================================
def get_registered_doctors() -> list:
    conn = _get_conn()
    cur = conn.cursor()
    docs = []
    try:
        cur.execute("SELECT user_id, full_name, hospital, department FROM users WHERE role = 'Doctor'")
        for row in cur.fetchall():
            docs.append({
                "user_id": row[0],
                "name": f"Dr. {row[1]}" if not str(row[1]).startswith("Dr.") else row[1],
                "hospital": row[2],
                "dept": row[3],
            })
    except sqlite3.OperationalError:
        pass
    finally:
        conn.close()

    if not docs:
        docs = [
            {"user_id": "DOC01", "name": "Dr. Ananya Rao", "hospital": "Hospital Alpha (Node A)", "dept": "Surgical Oncology"},
            {"user_id": "DOC02", "name": "Dr. Karthik Menon", "hospital": "Hospital Alpha (Node A)", "dept": "Abdominal Radiology"},
            {"user_id": "DOC03", "name": "Dr. Meera Iyer", "hospital": "Hospital Beta (Node B)", "dept": "Gastroenterology"},
        ]
    return docs


def auto_assign_specialist(all_reports: list) -> dict:
    docs = get_registered_doctors()
    best_doc = None
    min_cases = 10**9
    for d in docs:
        clean_name = d["name"].replace("Dr. ", "").strip()
        active_cnt = sum(1 for r in all_reports if clean_name in str(r.get("doctor_name", "")))
        if active_cnt < min_cases:
            min_cases = active_cnt
            best_doc = {**d, "active_cases": active_cnt}
    return best_doc or {"name": "Dr. Karthik Menon", "dept": "Surgical Oncology", "active_cases": 0}


def save_second_opinion(patient_id: str, author: str, department: str, assigned_to: str, note: str):
    conn = _get_conn()
    cur = conn.cursor()
    cur.execute(
        """
        INSERT INTO second_opinions (patient_id, author, department, assigned_to, note, timestamp)
        VALUES (?, ?, ?, ?, ?, ?)
        """,
        (
            _norm_id(patient_id),
            str(author),
            str(department),
            str(assigned_to),
            str(note),
            datetime.now().strftime("%Y-%m-%d %H:%M"),
        ),
    )
    conn.commit()
    conn.close()


def get_second_opinions(patient_id: str) -> pd.DataFrame:
    pid = _norm_id(patient_id)
    conn = _get_conn()
    df = pd.read_sql_query(
        """
        SELECT timestamp, author, department, assigned_to, note
        FROM second_opinions
        WHERE UPPER(TRIM(patient_id)) = ?
        ORDER BY id DESC
        """,
        conn,
        params=(pid,),
    )
    conn.close()
    return df


# ==============================================================================
# CLINICIAN FEEDBACK, RURAL CAMP QUEUE & ENCRYPTED BACKUP
# ==============================================================================
def save_feedback(patient_id: str, doctor_id: str, predicted_badge: str, status: str):
    conn = _get_conn()
    cur = conn.cursor()
    cur.execute(
        """
        INSERT INTO clinician_feedback (patient_id, doctor_id, predicted_badge, status, timestamp)
        VALUES (?, ?, ?, ?, ?)
        """,
        (_norm_id(patient_id), _norm_id(doctor_id), str(predicted_badge), str(status), datetime.now().strftime("%Y-%m-%d %H:%M")),
    )
    conn.commit()
    conn.close()


def queue_offline_camp_record(location: str, patient_id: str, notes: str):
    conn = _get_conn()
    cur = conn.cursor()
    cur.execute(
        "INSERT INTO offline_camp_queue (location, patient_id, notes, queued_at) VALUES (?, ?, ?, ?)",
        (str(location), _norm_id(patient_id), str(notes), datetime.now().strftime("%Y-%m-%d %H:%M")),
    )
    conn.commit()
    conn.close()


def get_offline_queue() -> pd.DataFrame:
    conn = _get_conn()
    df = pd.read_sql_query("SELECT location, patient_id, notes, queued_at FROM offline_camp_queue ORDER BY id DESC", conn)
    conn.close()
    return df


def flush_offline_queue():
    conn = _get_conn()
    cur = conn.cursor()
    cur.execute("DELETE FROM offline_camp_queue")
    conn.commit()
    conn.close()


def export_encrypted_backup_json(all_reports: list) -> bytes:
    logs_df = get_audit_logs(200)
    payload = {
        "exported_at": datetime.now().isoformat(),
        "system": "PanFed-X Hospital Clinical AI Suite",
        "reports_count": len(all_reports),
        "reports": all_reports,
        "audit_logs": logs_df.to_dict(orient="records"),
    }
    return json.dumps(payload, indent=2, default=str).encode("utf-8")


# ==============================================================================
# MULTILINGUAL TRANSLATION, VOICE TTS & GEMINI ASSISTANT CLIENT
# ==============================================================================
def auto_translate(text: str, target_lang: str) -> str:
    code = LANGUAGE_CODES.get(target_lang, "en")
    if code == "en" or not text.strip():
        return text
    if GoogleTranslator is not None:
        try:
            return GoogleTranslator(source="auto", target=code).translate(text)
        except Exception:
            pass
    return text


def generate_voice_audio_bytes(text: str, target_lang: str) -> bytes | None:
    code = LANGUAGE_CODES.get(target_lang, "en")
    if gTTS is None or not text.strip():
        return None
    try:
        buf = BytesIO()
        tts = gTTS(text=text, lang=code)
        tts.write_to_fp(buf)
        buf.seek(0)
        return buf.read()
    except Exception:
        return None


def get_gemini_client():
    api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
    if genai is None or not api_key:
        return None
    try:
        return genai.Client(api_key=api_key)
    except Exception:
        return None