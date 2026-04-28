"""utils/database.py — SQLite history with health_score column."""
import sqlite3, json, os
from datetime import datetime

DB_PATH = os.path.join("database", "predictions.db")

def init_db():
    os.makedirs("database", exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    cur  = conn.cursor()
    cur.execute("""
        CREATE TABLE IF NOT EXISTS predictions (
            id           INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp    TEXT NOT NULL,
            patient_id   TEXT,
            age          REAL,
            gender       TEXT,
            probability  REAL,
            risk_level   TEXT,
            prediction   INTEGER,
            health_score REAL,
            features     TEXT,
            shap_top     TEXT
        )""")
    # Add health_score column if upgrading from old schema
    try: cur.execute("ALTER TABLE predictions ADD COLUMN health_score REAL")
    except: pass
    conn.commit(); conn.close()

def save_prediction(patient_id, age, gender, probability, risk_level, prediction,
                    features, shap_top, health_score=None):
    init_db()
    conn = sqlite3.connect(DB_PATH); cur = conn.cursor()
    cur.execute("""INSERT INTO predictions
        (timestamp,patient_id,age,gender,probability,risk_level,prediction,health_score,features,shap_top)
        VALUES(?,?,?,?,?,?,?,?,?,?)""",
        (datetime.now().strftime("%Y-%m-%d %H:%M:%S"), patient_id, age, gender,
         probability, risk_level, prediction, health_score,
         json.dumps(features), json.dumps(shap_top)))
    conn.commit(); rid = cur.lastrowid; conn.close()
    return rid

def get_history(limit=100, patient_id=None):
    init_db()
    conn = sqlite3.connect(DB_PATH); conn.row_factory = sqlite3.Row; cur = conn.cursor()
    if patient_id:
        cur.execute("SELECT id,timestamp,patient_id,age,gender,probability,risk_level,prediction,health_score FROM predictions WHERE patient_id=? ORDER BY id DESC LIMIT ?", (patient_id,limit))
    else:
        cur.execute("SELECT id,timestamp,patient_id,age,gender,probability,risk_level,prediction,health_score FROM predictions ORDER BY id DESC LIMIT ?", (limit,))
    rows=[dict(r) for r in cur.fetchall()]; conn.close(); return rows

def get_record(record_id):
    init_db()
    conn = sqlite3.connect(DB_PATH); conn.row_factory = sqlite3.Row; cur = conn.cursor()
    cur.execute("SELECT * FROM predictions WHERE id=?", (record_id,))
    row = cur.fetchone(); conn.close()
    if row:
        d=dict(row)
        d["features"] = json.loads(d.get("features","{}") or "{}")
        d["shap_top"]  = json.loads(d.get("shap_top","[]") or "[]")
        return d
    return None

def get_trend(patient_id):
    init_db()
    conn = sqlite3.connect(DB_PATH); conn.row_factory = sqlite3.Row; cur = conn.cursor()
    cur.execute("SELECT timestamp,probability,risk_level,health_score FROM predictions WHERE patient_id=? ORDER BY id ASC",(patient_id,))
    rows=[dict(r) for r in cur.fetchall()]; conn.close(); return rows

def get_all_patient_ids():
    init_db()
    conn = sqlite3.connect(DB_PATH); cur = conn.cursor()
    cur.execute("SELECT DISTINCT patient_id FROM predictions WHERE patient_id != 'unknown' ORDER BY patient_id")
    rows=[r[0] for r in cur.fetchall()]; conn.close(); return rows
