
import sqlite3
from pathlib import Path
from datetime import datetime


BASE_DIR = Path(__file__).resolve().parents[1]
DATABASE_PATH = BASE_DIR / "webapp" / "veritext.db"


def get_connection():
    connection = sqlite3.connect(DATABASE_PATH)
    connection.row_factory = sqlite3.Row
    return connection


def initialize_database():
    connection = get_connection()

    connection.execute("""
        CREATE TABLE IF NOT EXISTS prediction_history (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            filename TEXT,
            prediction TEXT NOT NULL,
            ai_probability REAL,
            human_probability REAL,
            word_count INTEGER,
            character_count INTEGER,
            status TEXT NOT NULL,
            created_at TEXT NOT NULL
        )
    """)

    connection.commit()
    connection.close()


def save_prediction(result, filename="Pasted Text"):
    connection = get_connection()

    connection.execute("""
        INSERT INTO prediction_history (
            filename,
            prediction,
            ai_probability,
            human_probability,
            word_count,
            character_count,
            status,
            created_at
        )
        VALUES (?, ?, ?, ?, ?, ?, ?, ?)
    """, (
        filename,
        result.get("prediction", "Insufficient Text"),
        result.get("ai_probability"),
        result.get("human_probability"),
        result.get("word_count", 0),
        result.get("character_count", 0),
        result.get("status", "unknown"),
        datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    ))

    connection.commit()
    connection.close()


def get_all_history():
    connection = get_connection()

    records = connection.execute("""
        SELECT * FROM prediction_history
        ORDER BY id DESC
    """).fetchall()

    connection.close()
    return records


def get_dashboard_stats():
    connection = get_connection()

    stats = connection.execute("""
        SELECT
            COUNT(*) AS total,
            SUM(CASE WHEN prediction = 'AI-generated'
                THEN 1 ELSE 0 END) AS ai_count,
            SUM(CASE WHEN prediction = 'Human-written'
                THEN 1 ELSE 0 END) AS human_count,
            SUM(CASE WHEN status = 'insufficient_text'
                THEN 1 ELSE 0 END) AS insufficient_count
        FROM prediction_history
    """).fetchone()

    connection.close()

    return {
        "total": stats["total"] or 0,
        "ai_count": stats["ai_count"] or 0,
        "human_count": stats["human_count"] or 0,
        "insufficient_count": stats["insufficient_count"] or 0
    }


def delete_history(record_id):
    connection = get_connection()

    connection.execute(
        "DELETE FROM prediction_history WHERE id = ?",
        (record_id,)
    )

    connection.commit()
    connection.close()
