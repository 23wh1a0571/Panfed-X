import os
import sqlite3
import hashlib
from datetime import datetime

DB_PATH = "data/panfedx.db"


def get_conn():
    os.makedirs("data", exist_ok=True)
    conn = sqlite3.connect(DB_PATH, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    conn = get_conn()
    cur = conn.cursor()
    cur.execute("""
        CREATE TABLE IF NOT EXISTS users (
            user_id TEXT PRIMARY KEY,
            full_name TEXT NOT NULL,
            role TEXT NOT NULL,
            hospital TEXT,
            department TEXT,
            password_hash TEXT NOT NULL,
            created_at TEXT NOT NULL
        )
    """)
    cur.execute("""
        CREATE TABLE IF NOT EXISTS reports_v2 (
            patient_id TEXT PRIMARY KEY,
            doctor_id TEXT NOT NULL,
            doctor_name TEXT NOT NULL,
            hospital TEXT NOT NULL,
            risk_idx INTEGER NOT NULL,
            badge TEXT NOT NULL,
            summary TEXT NOT NULL,
            action TEXT NOT NULL,
            patient_msg TEXT NOT NULL,
            diameter_mm REAL NOT NULL,
            prior_diameter_mm REAL NOT NULL,
            growth_rate_mm_yr REAL NOT NULL,
            cyst_vol_cm3 REAL NOT NULL,
            ca199 REAL NOT NULL,
            cea REAL NOT NULL,
            followup_date TEXT NOT NULL,
            timestamp TEXT NOT NULL
        )
    """)
    cur.execute("""
        CREATE TABLE IF NOT EXISTS patient_symptoms (
            patient_id TEXT PRIMARY KEY,
            symptoms TEXT NOT NULL,
            notes TEXT,
            updated_at TEXT NOT NULL
        )
    """)
    conn.commit()
    conn.close()


def _hash_pw(password: str) -> str:
    return hashlib.sha256(password.encode("utf-8")).hexdigest()


def register_user(user_id: str, full_name: str, role: str, password: str, hospital: str = "", department: str = ""):
    init_db()
    user_id = user_id.strip().upper()
    if not user_id or not full_name.strip() or len(password) < 4:
        return False, "Fill all fields (Password/PIN must be at least 4 characters)."

    conn = get_conn()
    cur = conn.cursor()
    cur.execute("SELECT user_id FROM users WHERE user_id = ?", (user_id,))
    if cur.fetchone():
        conn.close()
        return False, f"ID '{user_id}' is already registered. Please sign in."

    cur.execute(
        "INSERT INTO users (user_id, full_name, role, hospital, department, password_hash, created_at) VALUES (?, ?, ?, ?, ?, ?, ?)",
        (user_id, full_name.strip(), role, hospital, department, _hash_pw(password), datetime.now().strftime("%Y-%m-%d %H:%M")),
    )
    conn.commit()
    conn.close()
    return True, f"Account created for {full_name} ({user_id})! You can now sign in."


def authenticate_user(user_id: str, password: str, expected_role: str):
    init_db()
    user_id = user_id.strip().upper()
    conn = get_conn()
    cur = conn.cursor()
    cur.execute("SELECT * FROM users WHERE user_id = ? AND role = ?", (user_id, expected_role))
    row = cur.fetchone()
    conn.close()

    if not row:
        return None, f"No {expected_role} account found for '{user_id}'. Please register first."
    if row["password_hash"] != _hash_pw(password):
        return None, "Incorrect password / PIN."
    return dict(row), "Login successful."


def save_clinical_report(record: dict):
    init_db()
    conn = get_conn()
    cur = conn.cursor()
    cur.execute("""
        INSERT OR REPLACE INTO reports_v2 (
            patient_id, doctor_id, doctor_name, hospital, risk_idx,
            badge, summary, action, patient_msg, diameter_mm, prior_diameter_mm,
            growth_rate_mm_yr, cyst_vol_cm3, ca199, cea, followup_date, timestamp
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    """, (
        record["patient_id"].strip().upper(),
        record["doctor_id"],
        record["doctor_name"],
        record["hospital"],
        record["risk_idx"],
        record["badge"],
        record["summary"],
        record["action"],
        record["patient_msg"],
        record["diameter_mm"],
        record["prior_diameter_mm"],
        record["growth_rate_mm_yr"],
        record["cyst_vol_cm3"],
        record["ca199"],
        record["cea"],
        record["followup_date"],
        record["timestamp"],
    ))
    conn.commit()
    conn.close()


def get_patient_report(patient_id: str):
    init_db()
    conn = get_conn()
    cur = conn.cursor()
    cur.execute("SELECT * FROM reports_v2 WHERE patient_id = ?", (patient_id.strip().upper(),))
    row = cur.fetchone()
    conn.close()
    return dict(row) if row else None


def get_all_reports():
    init_db()
    conn = get_conn()
    cur = conn.cursor()
    cur.execute("SELECT * FROM reports_v2 ORDER BY timestamp DESC")
    rows = [dict(r) for r in cur.fetchall()]
    conn.close()
    return rows


def save_patient_symptoms(patient_id: str, symptoms_list: list, notes: str = ""):
    init_db()
    conn = get_conn()
    cur = conn.cursor()
    cur.execute(
        "INSERT OR REPLACE INTO patient_symptoms (patient_id, symptoms, notes, updated_at) VALUES (?, ?, ?, ?)",
        (patient_id.strip().upper(), ", ".join(symptoms_list) if symptoms_list else "None reported", notes.strip(), datetime.now().strftime("%Y-%m-%d %H:%M")),
    )
    conn.commit()
    conn.close()


def get_patient_symptoms(patient_id: str):
    init_db()
    conn = get_conn()
    cur = conn.cursor()
    cur.execute("SELECT * FROM patient_symptoms WHERE patient_id = ?", (patient_id.strip().upper(),))
    row = cur.fetchone()
    conn.close()
    return dict(row) if row else {"symptoms": "None reported yet", "notes": "", "updated_at": "N/A"}