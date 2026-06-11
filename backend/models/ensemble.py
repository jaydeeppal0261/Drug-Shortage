"""
Ensemble predictor for the Drug Shortage Prediction System.

Combines XGBoost (shortage probability) and LSTM (stock-level forecast) into
a unified prediction pipeline.  Gracefully degrades to XGBoost-only when the
LSTM is unavailable or fails.
"""

import json
import logging
import os
from collections import defaultdict
from datetime import datetime, timedelta
from typing import Any, Dict, List, Optional

import numpy as np

from backend.data.database import DrugShortageDB
from backend.models.xgboost_model import XGBoostShortagePredictor
from backend.models.lstm_model import LSTMForecaster

logger = logging.getLogger(__name__)

# Default model artefact paths (relative to project root)
_PROJECT_ROOT = os.path.abspath(
    os.path.join(os.path.dirname(__file__), os.pardir, os.pardir)
)
_MODEL_DIR = os.path.join(_PROJECT_ROOT, "backend", "models", "saved")
_XGB_MODEL_PATH = os.path.join(_MODEL_DIR, "xgboost_shortage.pkl")
_LSTM_MODEL_PATH = os.path.join(_MODEL_DIR, "lstm_forecaster")


class EnsemblePredictor:
    """
    Unified prediction interface that orchestrates the XGBoost risk
    classifier and the LSTM stock-level forecaster.

    Parameters
    ----------
    db_path : str
        Path to the SQLite database file.
    """

    def __init__(self, db_path: Optional[str] = None) -> None:
        if db_path is None:
            db_path = os.path.join(
                _PROJECT_ROOT, "backend", "data", "drug_shortage.db"
            )
        self.db = DrugShortageDB(db_path)
        self.xgb_model = XGBoostShortagePredictor()
        self.lstm_model = LSTMForecaster(sequence_length=90, forecast_horizon=30)
        self._xgb_ready = False
        self._lstm_ready = False

        # Try loading persisted models
        self._try_load_models()

    # ------------------------------------------------------------------
    # Model loading
    # ------------------------------------------------------------------

    def _try_load_models(self) -> None:
        """Attempt to load pre-trained models from disk."""
        try:
            if os.path.exists(_XGB_MODEL_PATH):
                self.xgb_model.load_model(_XGB_MODEL_PATH)
                self._xgb_ready = True
                logger.info("XGBoost model loaded from %s", _XGB_MODEL_PATH)
        except Exception as exc:
            logger.warning("Failed to load XGBoost model: %s", exc)

        try:
            if os.path.exists(_LSTM_MODEL_PATH):
                self.lstm_model.load_model(_LSTM_MODEL_PATH)
                self._lstm_ready = True
                logger.info("LSTM model loaded from %s", _LSTM_MODEL_PATH)
        except Exception as exc:
            logger.warning("Failed to load LSTM model: %s", exc)

    # ------------------------------------------------------------------
    # Training
    # ------------------------------------------------------------------

    def train_models(self) -> Dict[str, Any]:
        """
        Load data from the database, train both models, and persist them.

        Returns
        -------
        dict with training metrics for each sub-model.
        """
        results: Dict[str, Any] = {}
        drugs = self.db.get_all_drugs()

        # ---- Prepare grouped data for XGBoost ----
        supply_by_drug: Dict[int, List[Dict]] = defaultdict(list)
        inventory_by_drug: Dict[int, List[Dict]] = defaultdict(list)

        logger.info("Loading supply-chain and inventory data for %d drugs …", len(drugs))

        for drug in drugs:
            did = drug["drug_id"]
            supply_by_drug[did] = self.db.get_supply_chain(did, days=365)
            inventory_by_drug[did] = self.db.get_inventory(did, days=365)

        # ---- Train XGBoost ----
        logger.info("Training XGBoost model …")
        try:
            xgb_metrics = self.xgb_model.train(drugs, supply_by_drug, inventory_by_drug)
            self.xgb_model.save_model(_XGB_MODEL_PATH)
            self._xgb_ready = True
            results["xgboost"] = xgb_metrics
            logger.info("XGBoost training complete – AUC: %.4f", xgb_metrics.get("cv_auc_mean", 0))
        except Exception as exc:
            logger.error("XGBoost training failed: %s", exc, exc_info=True)
            results["xgboost"] = {"status": "failed", "error": str(exc)}

        # ---- Train LSTM ----
        logger.info("Training LSTM model …")
        try:
            # Concatenate all inventory records (sorted by drug, then date)
            all_inv: List[Dict] = []
            for did in sorted(inventory_by_drug):
                all_inv.extend(inventory_by_drug[did])

            if len(all_inv) >= self.lstm_model.sequence_length + self.lstm_model.forecast_horizon:
                X, y = self.lstm_model.prepare_sequences(all_inv)
                lstm_metrics = self.lstm_model.train(X, y, epochs=50, batch_size=32)
                if lstm_metrics.get("status") != "skipped":
                    self.lstm_model.save_model(_LSTM_MODEL_PATH)
                    self._lstm_ready = True
                results["lstm"] = lstm_metrics
            else:
                results["lstm"] = {
                    "status": "skipped",
                    "reason": "insufficient_data",
                }
        except Exception as exc:
            logger.warning("LSTM training failed (will use fallback): %s", exc)
            results["lstm"] = {"status": "failed", "error": str(exc)}

        return results

    # ------------------------------------------------------------------
    # Prediction
    # ------------------------------------------------------------------

    def predict_drug(self, drug_id: int) -> Dict[str, Any]:
        """
        Generate a comprehensive prediction for a single drug.

        Returns
        -------
        dict matching the schema specified in the project requirements.
        """
        drug = self.db.get_drug(drug_id)
        if drug is None:
            raise ValueError(f"Drug with id {drug_id} not found.")

        supply_records = self.db.get_supply_chain(drug_id, days=365)
        inventory_records = self.db.get_inventory(drug_id, days=365)

        # ---- XGBoost prediction ----
        features = self.xgb_model.prepare_features(drug, supply_records, inventory_records)

        if self._xgb_ready:
            xgb_result = self.xgb_model.predict(features)
        else:
            # Heuristic fallback when XGBoost not available
            xgb_result = self._heuristic_risk(drug, supply_records, inventory_records)

        shortage_prob = xgb_result["shortage_probability"]
        risk_tier = self.get_risk_tier(shortage_prob)

        # ---- LSTM forecast ----
        try:
            lstm_result = self.lstm_model.predict(inventory_records)
        except Exception as exc:
            logger.debug("LSTM predict failed – using fallback: %s", exc)
            lstm_result = self.lstm_model._fallback_predict(inventory_records)

        predicted_stocks = lstm_result["predicted_stock"]
        lower_bounds = lstm_result["lower_bound"]
        upper_bounds = lstm_result["upper_bound"]

        # ---- Compute derived metrics ----
        today = datetime.now().date()

        # Days until shortage: find first day where predicted stock <= 0
        days_until_shortage = 180  # default: no shortage in horizon
        for i, ps in enumerate(predicted_stocks):
            if ps <= 0:
                days_until_shortage = i + 1
                break

        # Confidence score based on XGBoost CV + data density
        data_density = min(len(supply_records) + len(inventory_records), 500) / 500
        confidence = round(0.6 + 0.4 * data_density, 2)

        # Current metrics
        current_stock = int(inventory_records[-1]["stock_level"]) if inventory_records else 0
        avg_demand = float(
            np.mean([r["demand_actual"] for r in inventory_records[-30:]]) if inventory_records else 0
        )
        latest_sc = supply_records[-1] if supply_records else {}
        lead_time_current = float(latest_sc.get("lead_time_days", 0))
        lead_time_baseline = float(latest_sc.get("lead_time_baseline", lead_time_current))
        mfg_capacity = float(latest_sc.get("manufacturing_capacity_pct", 0))

        # ---- Top risk factors ----
        importances = xgb_result.get("feature_importances", {})
        shap_vals = xgb_result.get("shap_values")
        top_risk_factors = self._build_risk_factors(
            features, importances, shap_vals, drug, supply_records, inventory_records
        )

        # ---- 30-day forecast list ----
        forecast_30d = []
        for i in range(min(len(predicted_stocks), 30)):
            forecast_30d.append(
                {
                    "day": i + 1,
                    "date": (today + timedelta(days=i + 1)).isoformat(),
                    "predicted_stock": round(predicted_stocks[i], 1),
                    "lower_bound": round(lower_bounds[i], 1),
                    "upper_bound": round(upper_bounds[i], 1),
                }
            )

        return {
            "drug_id": drug_id,
            "drug_name": drug.get("generic_name", "Unknown"),
            "ndc_code": drug.get("ndc_code", ""),
            "therapeutic_class": drug.get("therapeutic_class", ""),
            "manufacturer": drug.get("manufacturer", ""),
            "shortage_probability": round(shortage_prob, 4),
            "risk_tier": risk_tier,
            "days_until_shortage": days_until_shortage,
            "confidence_score": confidence,
            "top_risk_factors": top_risk_factors,
            "forecast_30d": forecast_30d,
            "current_stock": current_stock,
            "avg_daily_demand": round(avg_demand, 1),
            "lead_time_current": round(lead_time_current, 1),
            "lead_time_baseline": round(lead_time_baseline, 1),
            "manufacturing_capacity": round(mfg_capacity, 1),
        }

    # ------------------------------------------------------------------

    def predict_all_drugs(self) -> List[Dict[str, Any]]:
        """
        Run predictions for every drug and persist results to the database.

        Returns
        -------
        list of prediction dicts.
        """
        drugs = self.db.get_all_drugs()
        predictions: List[Dict[str, Any]] = []
        today = datetime.now().isoformat()

        logger.info("Running predictions for %d drugs …", len(drugs))

        for i, drug in enumerate(drugs):
            try:
                pred = self.predict_drug(drug["drug_id"])
                # Save to DB
                self.db.save_prediction(
                    {
                        "drug_id": pred["drug_id"],
                        "prediction_date": today,
                        "shortage_probability": pred["shortage_probability"],
                        "risk_tier": pred["risk_tier"],
                        "days_until_shortage": pred["days_until_shortage"],
                        "confidence_score": pred["confidence_score"],
                        "top_risk_factors": pred["top_risk_factors"],
                        "forecast_30d": pred["forecast_30d"],
                        "created_at": today,
                    }
                )
                predictions.append(pred)

                if (i + 1) % 50 == 0:
                    logger.info("  … predicted %d / %d drugs", i + 1, len(drugs))

            except Exception as exc:
                logger.error(
                    "Prediction failed for drug_id=%d: %s",
                    drug["drug_id"],
                    exc,
                    exc_info=True,
                )

        logger.info("Predictions complete: %d / %d succeeded.", len(predictions), len(drugs))
        return predictions

    # ------------------------------------------------------------------
    # Risk-tier helper
    # ------------------------------------------------------------------

    @staticmethod
    def get_risk_tier(probability: float) -> str:
        """
        Map a shortage probability to a human-readable risk tier.

        Thresholds:
            ≥ 0.75  →  Critical
            ≥ 0.50  →  High
            ≥ 0.25  →  Medium
            < 0.25  →  Low
        """
        if probability >= 0.75:
            return "Critical"
        if probability >= 0.50:
            return "High"
        if probability >= 0.25:
            return "Medium"
        return "Low"

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _heuristic_risk(
        drug: Dict[str, Any],
        supply_records: List[Dict[str, Any]],
        inventory_records: List[Dict[str, Any]],
    ) -> Dict[str, Any]:
        """Quick rule-based risk estimation as a fallback."""
        score = 0.0

        if drug.get("single_source") == 1:
            score += 0.20
        if drug.get("shortage_status") == "Currently in Shortage":
            score += 0.35

        if supply_records:
            latest = supply_records[-1]
            lt = latest.get("lead_time_days", 0)
            bl = latest.get("lead_time_baseline", lt) or lt
            if bl > 0 and (lt - bl) / bl > 0.3:
                score += 0.15
            if latest.get("manufacturing_capacity_pct", 100) < 60:
                score += 0.15
            if latest.get("raw_material_availability", 100) < 50:
                score += 0.10

        if inventory_records:
            dos = inventory_records[-1].get("days_of_supply", 30)
            if dos < 7:
                score += 0.15
            elif dos < 14:
                score += 0.05

        score = min(score, 1.0)

        return {
            "shortage_probability": score,
            "risk_tier": EnsemblePredictor.get_risk_tier(score),
            "feature_importances": {},
            "shap_values": None,
        }

    def _build_risk_factors(
        self,
        features: "np.ndarray",
        importances: Dict[str, float],
        shap_values: Optional[Dict[str, float]],
        drug: Dict[str, Any],
        supply_records: List[Dict[str, Any]],
        inventory_records: List[Dict[str, Any]],
    ) -> List[Dict[str, Any]]:
        """Produce a human-readable top-risk-factors list (max 5)."""
        feature_names = self.xgb_model.feature_names
        impact_source = shap_values if shap_values else importances

        descriptions = {
            "lead_time_change_pct": "Lead time deviation from baseline",
            "avg_manufacturing_capacity": "Average manufacturing capacity utilization",
            "min_raw_material_availability": "Minimum raw material availability",
            "days_of_supply_trend": "Trend in days-of-supply over recent period",
            "demand_volatility": "Demand variability (coefficient of variation)",
            "avg_geopolitical_risk": "Geopolitical risk in API sourcing regions",
            "quality_compliance_trend": "Trend in quality / GMP compliance scores",
            "single_source_flag": "Single-source dependency risk",
            "num_manufacturers": "Number of approved manufacturers",
            "shipping_delay_avg": "Average shipping / logistics delays",
            "avg_batch_yield": "Average manufacturing batch yield rate",
            "stock_to_demand_ratio": "Current stock-to-demand coverage ratio",
        }

        factors = []
        for name in feature_names:
            impact = abs(impact_source.get(name, 0))
            idx = feature_names.index(name)
            value = float(features[idx]) if idx < len(features) else 0

            # Determine direction
            direction = "neutral"
            if name in (
                "lead_time_change_pct",
                "demand_volatility",
                "avg_geopolitical_risk",
                "shipping_delay_avg",
                "single_source_flag",
            ):
                direction = "increasing" if value > 0 else "stable"
            elif name in (
                "avg_manufacturing_capacity",
                "min_raw_material_availability",
                "quality_compliance_trend",
                "avg_batch_yield",
                "stock_to_demand_ratio",
                "num_manufacturers",
                "days_of_supply_trend",
            ):
                direction = "decreasing" if value < 50 else "stable"

            factors.append(
                {
                    "factor": name,
                    "impact": round(impact, 4),
                    "description": descriptions.get(name, name),
                    "direction": direction,
                }
            )

        # Sort by absolute impact descending, take top 5
        factors.sort(key=lambda f: f["impact"], reverse=True)
        return factors[:5]
