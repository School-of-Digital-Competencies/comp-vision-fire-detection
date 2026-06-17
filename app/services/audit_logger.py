"""SQLite-backed historical audit logger."""

import sqlite3
from pathlib import Path
from datetime import datetime
from typing import Any
from loguru import logger

from app.config.settings import get_settings


class AuditLogger:
    """Service to track runs and decisions in a local SQLite database."""

    def __init__(self, db_path: Path | None = None):
        if db_path is None:
            settings = get_settings()
            # Ensure the output directory exists
            settings.output_dir.mkdir(parents=True, exist_ok=True)
            self.db_path = settings.output_dir / "audit_logs.db"
        else:
            self.db_path = db_path

        self._init_db()

    def _init_db(self) -> None:
        try:
            with sqlite3.connect(self.db_path) as conn:
                cursor = conn.cursor()
                cursor.execute(
                    """
                    CREATE TABLE IF NOT EXISTS audit_logs (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        run_id TEXT NOT NULL UNIQUE,
                        timestamp DATETIME NOT NULL,
                        filename TEXT NOT NULL,
                        type TEXT NOT NULL,
                        fire_detected BOOLEAN NOT NULL,
                        smoke_detected BOOLEAN NOT NULL,
                        risk_level TEXT NOT NULL,
                        confidence REAL NOT NULL,
                        processing_time_ms REAL NOT NULL,
                        preview_url TEXT
                    )
                    """
                )
                
                # Dynamic migration to append column to existing tables
                cursor.execute("PRAGMA table_info(audit_logs)")
                columns = [col[1] for col in cursor.fetchall()]
                if "preview_url" not in columns:
                    cursor.execute("ALTER TABLE audit_logs ADD COLUMN preview_url TEXT")
                    
                conn.commit()
        except Exception as exc:
            logger.error("Failed to initialize audit log database: {}", exc)

    def log_run(
        self,
        run_id: str,
        filename: str,
        run_type: str,
        fire_detected: bool,
        smoke_detected: bool,
        risk_level: str,
        confidence: float,
        processing_time_ms: float,
        timestamp: datetime | None = None,
        preview_url: str | None = None,
    ) -> None:
        """Saves a new run or decision to the database."""
        try:
            if timestamp is None:
                timestamp_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            else:
                timestamp_str = timestamp.strftime("%Y-%m-%d %H:%M:%S")

            with sqlite3.connect(self.db_path) as conn:
                cursor = conn.cursor()
                cursor.execute(
                    """
                    INSERT OR REPLACE INTO audit_logs 
                    (run_id, timestamp, filename, type, fire_detected, smoke_detected, risk_level, confidence, processing_time_ms, preview_url)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        run_id,
                        timestamp_str,
                        filename,
                        run_type.lower(),
                        1 if fire_detected else 0,
                        1 if smoke_detected else 0,
                        risk_level.lower(),
                        confidence,
                        processing_time_ms,
                        preview_url,
                    ),
                )
                conn.commit()
        except Exception as exc:
            logger.error("Failed to write to audit log database: {}", exc)

    def get_logs(
        self,
        search: str | None = None,
        risk_level: str | None = None,
        run_type: str | None = None,
        limit: int = 100,
        offset: int = 0,
    ) -> list[dict]:
        """Queries the runs logs from the SQLite database with filtering and pagination."""
        try:
            query = (
                "SELECT run_id, timestamp, filename, type, fire_detected, "
                "smoke_detected, risk_level, confidence, processing_time_ms, preview_url "
                "FROM audit_logs WHERE 1=1"
            )
            params: list[Any] = []

            if search:
                query += " AND filename LIKE ?"
                params.append(f"%{search}%")

            if risk_level and risk_level.lower() != "all":
                query += " AND risk_level = ?"
                params.append(risk_level.lower())

            if run_type and run_type.lower() != "all":
                query += " AND type = ?"
                params.append(run_type.lower())

            query += " ORDER BY timestamp DESC LIMIT ? OFFSET ?"
            params.extend([limit, offset])

            with sqlite3.connect(self.db_path) as conn:
                conn.row_factory = sqlite3.Row
                cursor = conn.cursor()
                cursor.execute(query, params)
                rows = cursor.fetchall()
                results = []
                for row in rows:
                    d = dict(row)
                    d["fire_detected"] = bool(d["fire_detected"])
                    d["smoke_detected"] = bool(d["smoke_detected"])
                    results.append(d)
                return results
        except Exception as exc:
            logger.error("Failed to query audit logs: {}", exc)
            return []

    def get_stats(self) -> dict:
        """Retrieves overview/diagnostic aggregates from the audit logs."""
        try:
            with sqlite3.connect(self.db_path) as conn:
                conn.row_factory = sqlite3.Row
                cursor = conn.cursor()

                # Get total runs
                cursor.execute("SELECT COUNT(*) as total_runs FROM audit_logs")
                total_runs = cursor.fetchone()["total_runs"]

                if total_runs == 0:
                    return {
                        "total_runs": 0,
                        "fire_detections": 0,
                        "smoke_detections": 0,
                        "avg_processing_time_ms": 0.0,
                        "risk_distribution": {},
                    }

                # Get fire and smoke counts
                cursor.execute(
                    "SELECT SUM(fire_detected) as fire, SUM(smoke_detected) as smoke FROM audit_logs"
                )
                row = cursor.fetchone()
                fire_detections = row["fire"] or 0
                smoke_detections = row["smoke"] or 0

                # Get average latency
                cursor.execute("SELECT AVG(processing_time_ms) as avg_time FROM audit_logs")
                avg_time = cursor.fetchone()["avg_time"] or 0.0

                # Get risk level breakdown
                cursor.execute(
                    "SELECT risk_level, COUNT(*) as count FROM audit_logs GROUP BY risk_level"
                )
                rows = cursor.fetchall()
                risk_dist = {row["risk_level"]: row["count"] for row in rows}

                return {
                    "total_runs": total_runs,
                    "fire_detections": int(fire_detections),
                    "smoke_detections": int(smoke_detections),
                    "avg_processing_time_ms": round(avg_time, 2),
                    "risk_distribution": risk_dist,
                }
        except Exception as exc:
            logger.error("Failed to fetch audit log stats: {}", exc)
            return {
                "total_runs": 0,
                "fire_detections": 0,
                "smoke_detections": 0,
                "avg_processing_time_ms": 0.0,
                "risk_distribution": {},
            }

    def clear_logs(self) -> None:
        """Deletes all entries in the audit_logs table."""
        try:
            with sqlite3.connect(self.db_path) as conn:
                cursor = conn.cursor()
                cursor.execute("DELETE FROM audit_logs")
                conn.commit()
        except Exception as exc:
            logger.error("Failed to clear audit logs: {}", exc)
