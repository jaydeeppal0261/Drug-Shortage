"""
XGBoost-based shortage risk predictor for the Drug Shortage Prediction System.

Uses gradient-boosted trees to classify drugs by shortage risk based on
engineered features from supply-chain and inventory data.  Supports SHAP-based
feature importance when available, falling back to built-in XGBoost importance.
"""

import json
import logging
import os
import pickle
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import xgboost as xgb
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import classification_report, roc_auc_score
from sklearn.preprocessing import LabelEncoder

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Feature engineering helpers
# ---------------------------------------------------------------------------

FEATURE_NAMES: List[str] = [
    "lead_time_change_pct",
    "avg_manufacturing_capacity",
    "min_raw_material_availability",
    "days_of_supply_trend",
    "demand_volatility",
    "avg_geopolitical_risk",
    "quality_compliance_trend",
    "single_source_flag",
    "num_manufacturers",
    "shipping_delay_avg",
    "avg_batch_yield",
    "stock_to_demand_ratio",
]


def _slope(values: np.ndarray) -> float:
    """Compute simple linear-regression slope over ordered values."""
    if len(values) < 2:
        return 0.0
    x = np.arange(len(values), dtype=np.float64)
    x_mean = x.mean()
    y_mean = values.mean()
    denom = ((x - x_mean) ** 2).sum()
    if denom == 0:
        return 0.0
    return float(((x - x_mean) * (values - y_mean)).sum() / denom)


class XGBoostShortagePredictor:
    """XGBoost classifier that predicts drug shortage probability."""

    def __init__(self) -> None:
        self.model: Optional[xgb.XGBClassifier] = None
        self.label_encoder = LabelEncoder()
        self.feature_names = FEATURE_NAMES
        self._shap_available = False
        try:
            import shap  # noqa: F401
            self._shap_available = True
        except ImportError:
            logger.info("SHAP not installed – falling back to built-in importance.")

    # ------------------------------------------------------------------
    # Feature preparation
    # ------------------------------------------------------------------

    def prepare_features(
        self,
        drug: Dict[str, Any],
        supply_chain_records: List[Dict[str, Any]],
        inventory_records: List[Dict[str, Any]],
    ) -> np.ndarray:
        """
        Engineer a 1-D feature vector from a drug record and its associated
        supply-chain / inventory histories.

        Returns
        -------
        np.ndarray of shape ``(12,)``
        """
        # -- supply chain features (use last 30 records as proxy for 30 days)
        sc = supply_chain_records[-30:] if supply_chain_records else []

        if sc:
            latest_lt = sc[-1].get("lead_time_days", 0)
            baseline_lt = sc[-1].get("lead_time_baseline", latest_lt) or latest_lt
            lead_time_change_pct = (
                (latest_lt - baseline_lt) / max(baseline_lt, 1) * 100
            )
            avg_mfg_cap = float(np.mean([r.get("manufacturing_capacity_pct", 80) for r in sc]))
            min_raw_mat = float(np.min([r.get("raw_material_availability", 80) for r in sc]))
            avg_geo_risk = float(np.mean([r.get("geopolitical_risk_score", 0.1) for r in sc]))
            quality_vals = np.array([r.get("quality_compliance_score", 90) for r in sc], dtype=np.float64)
            quality_trend = _slope(quality_vals)
            ship_delay_avg = float(np.mean([r.get("shipping_delay_days", 0) for r in sc]))
            avg_batch = float(np.mean([r.get("batch_yield_rate", 90) for r in sc]))
        else:
            lead_time_change_pct = 0.0
            avg_mfg_cap = 85.0
            min_raw_mat = 80.0
            avg_geo_risk = 0.15
            quality_trend = 0.0
            ship_delay_avg = 1.0
            avg_batch = 92.0

        # -- inventory features (use last 30 records)
        inv = inventory_records[-30:] if inventory_records else []

        if inv:
            dos_vals = np.array([r.get("days_of_supply", 15) for r in inv], dtype=np.float64)
            days_of_supply_trend = _slope(dos_vals)

            demands = np.array([r.get("demand_actual", 100) for r in inv], dtype=np.float64)
            demand_mean = demands.mean() if demands.mean() != 0 else 1
            demand_volatility = float(demands.std() / demand_mean)

            current_stock = inv[-1].get("stock_level", 0)
            avg_demand = float(demand_mean)
            stock_to_demand = current_stock / max(avg_demand, 1)
        else:
            days_of_supply_trend = 0.0
            demand_volatility = 0.1
            stock_to_demand = 10.0

        # -- drug-level features
        single_source = float(drug.get("single_source", 0))
        num_manufacturers = float(drug.get("num_manufacturers", 3))

        features = np.array(
            [
                lead_time_change_pct,
                avg_mfg_cap,
                min_raw_mat,
                days_of_supply_trend,
                demand_volatility,
                avg_geo_risk,
                quality_trend,
                single_source,
                num_manufacturers,
                ship_delay_avg,
                avg_batch,
                stock_to_demand,
            ],
            dtype=np.float64,
        )

        return features

    # ------------------------------------------------------------------
    # Training
    # ------------------------------------------------------------------

    def train(
        self,
        drugs_data: List[Dict[str, Any]],
        supply_data: Dict[int, List[Dict[str, Any]]],
        inventory_data: Dict[int, List[Dict[str, Any]]],
    ) -> Dict[str, Any]:
        """
        Train the XGBoost model.

        Parameters
        ----------
        drugs_data : list of drug dicts
        supply_data : dict mapping drug_id → list of supply-chain dicts
        inventory_data : dict mapping drug_id → list of inventory dicts

        Returns
        -------
        dict with training metrics (accuracy, auc, classification_report).
        """
        X_list: List[np.ndarray] = []
        y_list: List[str] = []

        for drug in drugs_data:
            did = drug["drug_id"]
            sc_records = supply_data.get(did, [])
            inv_records = inventory_data.get(did, [])

            features = self.prepare_features(drug, sc_records, inv_records)
            X_list.append(features)

            status = drug.get("shortage_status", "No Shortage")
            # Binary label: 1 if currently in shortage, 0 otherwise
            y_list.append("shortage" if status == "Currently in Shortage" else "no_shortage")

        X = np.vstack(X_list)
        y_encoded = self.label_encoder.fit_transform(y_list)

        # Replace NaN / Inf
        X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)

        # Stratified K-fold cross-validation
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        cv_aucs: List[float] = []

        for train_idx, val_idx in skf.split(X, y_encoded):
            fold_model = xgb.XGBClassifier(
                n_estimators=200,
                max_depth=6,
                learning_rate=0.1,
                subsample=0.8,
                colsample_bytree=0.8,
                scale_pos_weight=max(
                    (y_encoded[train_idx] == 0).sum()
                    / max((y_encoded[train_idx] == 1).sum(), 1),
                    1,
                ),
                use_label_encoder=False,
                eval_metric="logloss",
                random_state=42,
            )
            fold_model.fit(X[train_idx], y_encoded[train_idx], verbose=False)
            proba = fold_model.predict_proba(X[val_idx])[:, 1]
            try:
                auc = roc_auc_score(y_encoded[val_idx], proba)
            except ValueError:
                auc = 0.5
            cv_aucs.append(auc)

        logger.info("CV AUC scores: %s  mean=%.4f", cv_aucs, np.mean(cv_aucs))

        # Final model on full data
        pos_count = max((y_encoded == 1).sum(), 1)
        neg_count = max((y_encoded == 0).sum(), 1)
        self.model = xgb.XGBClassifier(
            n_estimators=200,
            max_depth=6,
            learning_rate=0.1,
            subsample=0.8,
            colsample_bytree=0.8,
            scale_pos_weight=neg_count / pos_count,
            use_label_encoder=False,
            eval_metric="logloss",
            random_state=42,
        )
        self.model.fit(X, y_encoded, verbose=False)

        preds = self.model.predict(X)
        report = classification_report(
            y_encoded, preds, target_names=self.label_encoder.classes_, output_dict=True
        )

        return {
            "cv_auc_mean": float(np.mean(cv_aucs)),
            "cv_auc_std": float(np.std(cv_aucs)),
            "classification_report": report,
        }

    # ------------------------------------------------------------------
    # Prediction
    # ------------------------------------------------------------------

    def predict(self, features: np.ndarray) -> Dict[str, Any]:
        """
        Predict shortage probability for a single feature vector.

        Returns
        -------
        dict with keys: shortage_probability, risk_tier, feature_importances.
        """
        if self.model is None:
            raise RuntimeError("Model not trained. Call train() or load_model() first.")

        x = features.reshape(1, -1)
        x = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)

        proba = float(self.model.predict_proba(x)[0, 1])

        # Feature importances for this prediction
        importances = self.get_feature_importance()

        # Risk tier
        if proba >= 0.75:
            risk_tier = "Critical"
        elif proba >= 0.50:
            risk_tier = "High"
        elif proba >= 0.25:
            risk_tier = "Medium"
        else:
            risk_tier = "Low"

        # Attempt SHAP for per-instance explanation
        shap_values: Optional[Dict[str, float]] = None
        if self._shap_available and self.model is not None:
            try:
                import shap
                explainer = shap.TreeExplainer(self.model)
                sv = explainer.shap_values(x)
                if isinstance(sv, list):
                    sv = sv[1]  # class-1 (shortage)
                shap_values = {
                    name: float(sv[0, i])
                    for i, name in enumerate(self.feature_names)
                }
            except Exception as exc:
                logger.debug("SHAP explanation failed: %s", exc)

        return {
            "shortage_probability": proba,
            "risk_tier": risk_tier,
            "feature_importances": importances,
            "shap_values": shap_values,
        }

    # ------------------------------------------------------------------
    # Feature importance
    # ------------------------------------------------------------------

    def get_feature_importance(self) -> Dict[str, float]:
        """Return a dict mapping feature names to importance scores."""
        if self.model is None:
            return {name: 0.0 for name in self.feature_names}

        raw = self.model.feature_importances_
        return {
            name: float(raw[i]) for i, name in enumerate(self.feature_names)
        }

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def save_model(self, path: str) -> None:
        """Persist the trained model + encoder to *path* (pickle)."""
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        payload = {
            "model": self.model,
            "label_encoder": self.label_encoder,
            "feature_names": self.feature_names,
        }
        with open(path, "wb") as fh:
            pickle.dump(payload, fh)
        logger.info("XGBoost model saved to %s", path)

    def load_model(self, path: str) -> None:
        """Load a previously saved model from *path*."""
        if not os.path.exists(path):
            raise FileNotFoundError(f"Model file not found: {path}")
        with open(path, "rb") as fh:
            payload = pickle.load(fh)
        self.model = payload["model"]
        self.label_encoder = payload["label_encoder"]
        self.feature_names = payload.get("feature_names", FEATURE_NAMES)
        logger.info("XGBoost model loaded from %s", path)
