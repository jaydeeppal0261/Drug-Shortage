"""
Database access layer for the Drug Shortage Prediction System.

Provides the ``DrugShortageDB`` class which wraps a SQLite database and
exposes convenience methods for querying drugs, supply-chain records,
inventory data, predictions, dashboard summaries, alerts, and search.

All public methods return plain Python dicts (never sqlite3.Row objects).
"""

import json
import os
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timedelta
from typing import Any, Dict, Generator, List, Optional


_DEFAULT_DB_PATH = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "drug_shortage.db"
)


class DrugShortageDB:
    """Thin abstraction over the drug-shortage SQLite database."""

    def __init__(self, db_path: str = _DEFAULT_DB_PATH) -> None:
        """
        Parameters
        ----------
        db_path : str
            Absolute or relative path to the SQLite database file.
        """
        self.db_path = db_path
        if not os.path.exists(db_path):
            raise FileNotFoundError(
                f"Database not found at {db_path}. "
                "Run `python -m backend.data.generate_data` first."
            )

    # ------------------------------------------------------------------
    # Connection helpers
    # ------------------------------------------------------------------

    @contextmanager
    def _connect(self) -> Generator[sqlite3.Connection, None, None]:
        """Yield a connection with row_factory set to sqlite3.Row."""
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        try:
            yield conn
        finally:
            conn.close()

    @staticmethod
    def _rows_to_dicts(rows: List[sqlite3.Row]) -> List[Dict[str, Any]]:
        """Convert a list of sqlite3.Row objects to plain dicts."""
        return [dict(row) for row in rows]

    @staticmethod
    def _row_to_dict(row: Optional[sqlite3.Row]) -> Optional[Dict[str, Any]]:
        """Convert a single sqlite3.Row to a dict (or None)."""
        return dict(row) if row else None

    # ------------------------------------------------------------------
    # Drug queries
    # ------------------------------------------------------------------

    def get_all_drugs(self) -> List[Dict[str, Any]]:
        """Return every drug record as a list of dicts."""
        with self._connect() as conn:
            cur = conn.execute("SELECT * FROM drugs ORDER BY drug_id")
            return self._rows_to_dicts(cur.fetchall())

    def get_drug(self, drug_id: int) -> Optional[Dict[str, Any]]:
        """Return a single drug record by its ``drug_id``."""
        with self._connect() as conn:
            cur = conn.execute("SELECT * FROM drugs WHERE drug_id = ?", (drug_id,))
            return self._row_to_dict(cur.fetchone())

    def search_drugs(self, query: str) -> List[Dict[str, Any]]:
        """
        Search drugs by generic name, brand name, NDC code, therapeutic
        class, or manufacturer.  Case-insensitive partial match.
        """
        pattern = f"%{query}%"
        sql = """
            SELECT * FROM drugs
            WHERE generic_name   LIKE ? COLLATE NOCASE
               OR brand_name     LIKE ? COLLATE NOCASE
               OR ndc_code       LIKE ? COLLATE NOCASE
               OR therapeutic_class LIKE ? COLLATE NOCASE
               OR manufacturer   LIKE ? COLLATE NOCASE
            ORDER BY drug_id
        """
        with self._connect() as conn:
            cur = conn.execute(sql, (pattern,) * 5)
            return self._rows_to_dicts(cur.fetchall())

    # ------------------------------------------------------------------
    # Supply-chain queries
    # ------------------------------------------------------------------

    def get_supply_chain(
        self, drug_id: int, days: int = 90
    ) -> List[Dict[str, Any]]:
        """
        Return supply-chain records for *drug_id* over the last *days* days,
        ordered chronologically.
        """
        cutoff = (datetime.now() - timedelta(days=days)).strftime("%Y-%m-%d")
        sql = """
            SELECT * FROM supply_chain
            WHERE drug_id = ? AND date >= ?
            ORDER BY date
        """
        with self._connect() as conn:
            cur = conn.execute(sql, (drug_id, cutoff))
            return self._rows_to_dicts(cur.fetchall())

    # ------------------------------------------------------------------
    # Inventory queries
    # ------------------------------------------------------------------

    def get_inventory(
        self, drug_id: int, days: int = 90
    ) -> List[Dict[str, Any]]:
        """
        Return inventory records for *drug_id* over the last *days* days,
        ordered chronologically.
        """
        cutoff = (datetime.now() - timedelta(days=days)).strftime("%Y-%m-%d")
        sql = """
            SELECT * FROM inventory
            WHERE drug_id = ? AND date >= ?
            ORDER BY date
        """
        with self._connect() as conn:
            cur = conn.execute(sql, (drug_id, cutoff))
            return self._rows_to_dicts(cur.fetchall())

    # ------------------------------------------------------------------
    # Prediction queries
    # ------------------------------------------------------------------

    def get_latest_prediction(
        self, drug_id: int
    ) -> Optional[Dict[str, Any]]:
        """Return the most recent prediction for a given drug."""
        sql = """
            SELECT * FROM predictions
            WHERE drug_id = ?
            ORDER BY created_at DESC
            LIMIT 1
        """
        with self._connect() as conn:
            cur = conn.execute(sql, (drug_id,))
            row = cur.fetchone()
            if row is None:
                return None
            result = dict(row)
            # Deserialize JSON fields
            for key in ("top_risk_factors", "forecast_30d"):
                if result.get(key):
                    try:
                        result[key] = json.loads(result[key])
                    except (json.JSONDecodeError, TypeError):
                        pass
            return result

    def get_all_predictions(self) -> List[Dict[str, Any]]:
        """Return the latest prediction for every drug that has one."""
        sql = """
            SELECT p.*
            FROM predictions p
            INNER JOIN (
                SELECT drug_id, MAX(created_at) AS max_ts
                FROM predictions
                GROUP BY drug_id
            ) latest
            ON p.drug_id = latest.drug_id AND p.created_at = latest.max_ts
            ORDER BY p.shortage_probability DESC
        """
        with self._connect() as conn:
            cur = conn.execute(sql)
            rows = self._rows_to_dicts(cur.fetchall())
            for r in rows:
                for key in ("top_risk_factors", "forecast_30d"):
                    if r.get(key):
                        try:
                            r[key] = json.loads(r[key])
                        except (json.JSONDecodeError, TypeError):
                            pass
            return rows

    def save_prediction(self, prediction: Dict[str, Any]) -> None:
        """
        Insert a prediction dict into the predictions table.

        ``top_risk_factors`` and ``forecast_30d`` values are automatically
        serialized to JSON strings if they are lists / dicts.
        """
        pred = dict(prediction)  # copy so we don't mutate caller's dict

        for key in ("top_risk_factors", "forecast_30d"):
            val = pred.get(key)
            if val is not None and not isinstance(val, str):
                pred[key] = json.dumps(val)

        if "created_at" not in pred or pred["created_at"] is None:
            pred["created_at"] = datetime.now().isoformat()

        sql = """
            INSERT INTO predictions
                (drug_id, prediction_date, shortage_probability, risk_tier,
                 days_until_shortage, confidence_score, top_risk_factors,
                 forecast_30d, created_at)
            VALUES
                (:drug_id, :prediction_date, :shortage_probability, :risk_tier,
                 :days_until_shortage, :confidence_score, :top_risk_factors,
                 :forecast_30d, :created_at)
        """
        with self._connect() as conn:
            conn.execute(sql, pred)
            conn.commit()

    # ------------------------------------------------------------------
    # Dashboard / aggregate queries
    # ------------------------------------------------------------------

    def get_dashboard_summary(self) -> Dict[str, Any]:
        """
        Return a dashboard summary dict with:
          - total_drugs, shortage_count, resolved_count, no_shortage_count
          - shortage_pct
          - risk_distribution (from latest predictions)
          - avg_days_of_supply, avg_lead_time
          - top_therapeutic_classes  (by shortage count)
        """
        summary: Dict[str, Any] = {}

        with self._connect() as conn:
            # Drug status counts
            cur = conn.execute(
                "SELECT shortage_status, COUNT(*) AS cnt "
                "FROM drugs GROUP BY shortage_status"
            )
            status_counts = {row["shortage_status"]: row["cnt"] for row in cur}
            total = sum(status_counts.values())
            summary["total_drugs"] = total
            summary["shortage_count"] = status_counts.get(
                "Currently in Shortage", 0
            )
            summary["resolved_count"] = status_counts.get("Resolved", 0)
            summary["no_shortage_count"] = status_counts.get("No Shortage", 0)
            summary["shortage_pct"] = round(
                summary["shortage_count"] / max(total, 1) * 100, 1
            )

            # Risk distribution from predictions
            cur = conn.execute("""
                SELECT risk_tier, COUNT(*) AS cnt
                FROM (
                    SELECT p.risk_tier
                    FROM predictions p
                    INNER JOIN (
                        SELECT drug_id, MAX(created_at) AS max_ts
                        FROM predictions GROUP BY drug_id
                    ) latest
                    ON p.drug_id = latest.drug_id
                       AND p.created_at = latest.max_ts
                )
                GROUP BY risk_tier
            """)
            summary["risk_distribution"] = {
                row["risk_tier"]: row["cnt"] for row in cur
            }

            # Average days of supply (latest record per drug)
            cur = conn.execute("""
                SELECT AVG(days_of_supply) AS avg_dos
                FROM (
                    SELECT drug_id, days_of_supply
                    FROM inventory i
                    WHERE date = (
                        SELECT MAX(date) FROM inventory WHERE drug_id = i.drug_id
                    )
                )
            """)
            row = cur.fetchone()
            summary["avg_days_of_supply"] = round(
                row["avg_dos"] if row["avg_dos"] else 0, 1
            )

            # Average lead time (latest record per drug)
            cur = conn.execute("""
                SELECT AVG(lead_time_days) AS avg_lt
                FROM (
                    SELECT drug_id, lead_time_days
                    FROM supply_chain s
                    WHERE date = (
                        SELECT MAX(date) FROM supply_chain WHERE drug_id = s.drug_id
                    )
                )
            """)
            row = cur.fetchone()
            summary["avg_lead_time"] = round(
                row["avg_lt"] if row["avg_lt"] else 0, 1
            )

            # Top therapeutic classes by shortage count
            cur = conn.execute("""
                SELECT therapeutic_class, COUNT(*) AS cnt
                FROM drugs
                WHERE shortage_status = 'Currently in Shortage'
                GROUP BY therapeutic_class
                ORDER BY cnt DESC
                LIMIT 5
            """)
            summary["top_therapeutic_classes"] = [
                {"class": row["therapeutic_class"], "count": row["cnt"]}
                for row in cur
            ]

            # Top at-risk drugs
            cur = conn.execute("""
                SELECT 
                    d.drug_id,
                    d.generic_name AS drug_name,
                    d.therapeutic_class,
                    d.manufacturer,
                    p.shortage_probability,
                    p.risk_tier
                FROM predictions p
                INNER JOIN (
                    SELECT drug_id, MAX(created_at) AS max_ts
                    FROM predictions GROUP BY drug_id
                ) latest ON p.drug_id = latest.drug_id AND p.created_at = latest.max_ts
                JOIN drugs d ON d.drug_id = p.drug_id
                ORDER BY p.shortage_probability DESC
                LIMIT 10
            """)
            summary["top_at_risk_drugs"] = [
                {
                    "drug_id": row["drug_id"],
                    "drug_name": row["drug_name"],
                    "therapeutic_class": row["therapeutic_class"],
                    "manufacturer": row["manufacturer"],
                    "shortage_probability": row["shortage_probability"],
                    "risk_tier": row["risk_tier"]
                }
                for row in cur
            ]

        return summary

    # ------------------------------------------------------------------
    # Alerts
    # ------------------------------------------------------------------

    def get_alerts(self, limit: int = 50) -> List[Dict[str, Any]]:
        """
        Return high-risk predictions (Critical or High tier) joined with
        drug information, ordered by shortage_probability descending.
        """
        sql = """
            SELECT
                p.prediction_id,
                p.drug_id,
                d.generic_name,
                d.brand_name,
                d.therapeutic_class,
                d.manufacturer,
                p.shortage_probability,
                p.risk_tier,
                p.days_until_shortage,
                p.confidence_score,
                p.top_risk_factors,
                p.prediction_date,
                p.created_at
            FROM predictions p
            INNER JOIN (
                SELECT drug_id, MAX(created_at) AS max_ts
                FROM predictions GROUP BY drug_id
            ) latest
            ON p.drug_id = latest.drug_id AND p.created_at = latest.max_ts
            JOIN drugs d ON d.drug_id = p.drug_id
            WHERE p.risk_tier IN ('Critical', 'High')
            ORDER BY p.shortage_probability DESC
            LIMIT ?
        """
        with self._connect() as conn:
            cur = conn.execute(sql, (limit,))
            rows = self._rows_to_dicts(cur.fetchall())
            for r in rows:
                if r.get("top_risk_factors"):
                    try:
                        r["top_risk_factors"] = json.loads(r["top_risk_factors"])
                    except (json.JSONDecodeError, TypeError):
                        pass
            return rows
