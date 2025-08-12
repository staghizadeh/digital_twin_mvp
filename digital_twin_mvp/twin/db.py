
import sqlite3
import json
from typing import List, Dict, Any, Optional

DB_PATH = "twin.db"

SCHEMA = """
PRAGMA journal_mode=WAL;
CREATE TABLE IF NOT EXISTS plate_state (
    plate_id TEXT,
    well TEXT,
    time_h REAL,
    compound TEXT,
    dose_uM REAL,
    features_json TEXT,          -- serialized feature vector
    distance REAL,               -- distance from DMSO baseline
    pred_distance REAL,          -- predicted distance next step
    PRIMARY KEY (plate_id, well, time_h)
);
CREATE INDEX IF NOT EXISTS idx_plate_time ON plate_state(plate_id, time_h);
CREATE INDEX IF NOT EXISTS idx_plate_well ON plate_state(plate_id, well);
"""

def get_conn(db_path: str = DB_PATH):
    conn = sqlite3.connect(db_path, check_same_thread=False)
    return conn

def init_db(db_path: str = DB_PATH):
    conn = get_conn(db_path)
    cur = conn.cursor()
    for stmt in SCHEMA.strip().split(";"):
        if stmt.strip():
            cur.execute(stmt)
    conn.commit()
    conn.close()

def upsert_state(rows: List[Dict[str, Any]], db_path: str = DB_PATH):
    conn = get_conn(db_path)
    cur = conn.cursor()
    q = """INSERT OR REPLACE INTO plate_state
           (plate_id, well, time_h, compound, dose_uM, features_json, distance, pred_distance)
           VALUES (?, ?, ?, ?, ?, ?, ?, ?)"""
    data = []
    for r in rows:
        data.append((
            r["plate_id"], r["well"], r["time_h"], r["compound"], r["dose_uM"],
            json.dumps(r["features"]), r["distance"], r.get("pred_distance", None)
        ))
    cur.executemany(q, data)
    conn.commit()
    conn.close()

def fetch_plate_times(plate_id: str) -> list:
    conn = get_conn()
    cur = conn.cursor()
    cur.execute("SELECT DISTINCT time_h FROM plate_state WHERE plate_id=? ORDER BY time_h", (plate_id,))
    times = [t[0] for t in cur.fetchall()]
    conn.close()
    return times

def fetch_plate_snapshot(plate_id: str, time_h: float) -> list:
    conn = get_conn()
    cur = conn.cursor()
    cur.execute("""SELECT well, compound, dose_uM, distance, pred_distance
                   FROM plate_state WHERE plate_id=? AND time_h=?""",
                (plate_id, time_h))
    rows = cur.fetchall()
    conn.close()
    return [{"well": r[0], "compound": r[1], "dose_uM": r[2], "distance": r[3], "pred_distance": r[4]} for r in rows]

def fetch_well_series(plate_id: str, well: str) -> list:
    conn = get_conn()
    cur = conn.cursor()
    cur.execute("""SELECT time_h, distance, pred_distance, compound, dose_uM
                   FROM plate_state WHERE plate_id=? AND well=? ORDER BY time_h""",
                (plate_id, well))
    rows = cur.fetchall()
    conn.close()
    return [{"time_h": r[0], "distance": r[1], "pred_distance": r[2], "compound": r[3], "dose_uM": r[4]} for r in rows]
