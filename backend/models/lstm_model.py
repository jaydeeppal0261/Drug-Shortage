"""
LSTM-based stock-level forecaster for the Drug Shortage Prediction System.

Uses a Keras Sequential model with two LSTM layers to predict the next 30 days
of stock levels given a 90-day input sequence.  Falls back to simple linear
extrapolation when TensorFlow / Keras is unavailable.
"""

import logging
import os
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Check TensorFlow availability
# ---------------------------------------------------------------------------

_TF_AVAILABLE = False
try:
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")  # suppress TF info logs
    import tensorflow as tf
    from tensorflow import keras
    from tensorflow.keras.models import Sequential
    from tensorflow.keras.layers import LSTM, Dense, Dropout
    from tensorflow.keras.callbacks import EarlyStopping
    _TF_AVAILABLE = True
    logger.info("TensorFlow %s detected – LSTM forecaster enabled.", tf.__version__)
except ImportError:
    logger.warning(
        "TensorFlow not installed. LSTMForecaster will fall back to "
        "linear extrapolation."
    )


# ---------------------------------------------------------------------------
# Normalisation helpers
# ---------------------------------------------------------------------------

class _MinMaxScaler:
    """Minimal min-max scaler that avoids a sklearn dependency here."""

    def __init__(self) -> None:
        self.min_: Optional[np.ndarray] = None
        self.scale_: Optional[np.ndarray] = None

    def fit(self, data: np.ndarray) -> "_MinMaxScaler":
        self.min_ = data.min(axis=0)
        range_ = data.max(axis=0) - self.min_
        range_[range_ == 0] = 1.0  # avoid division by zero
        self.scale_ = range_
        return self

    def transform(self, data: np.ndarray) -> np.ndarray:
        assert self.min_ is not None and self.scale_ is not None
        return (data - self.min_) / self.scale_

    def fit_transform(self, data: np.ndarray) -> np.ndarray:
        return self.fit(data).transform(data)

    def inverse_transform_1d(self, data: np.ndarray, col_idx: int = 0) -> np.ndarray:
        """Inverse-transform a 1-D array using the parameters of *col_idx*."""
        assert self.min_ is not None and self.scale_ is not None
        return data * self.scale_[col_idx] + self.min_[col_idx]


# ---------------------------------------------------------------------------
# LSTM Forecaster
# ---------------------------------------------------------------------------

class LSTMForecaster:
    """
    Sequence-to-sequence stock-level forecaster.

    Parameters
    ----------
    sequence_length : int
        Number of past days used as input context (default 90).
    forecast_horizon : int
        Number of future days to predict (default 30).
    """

    INPUT_FEATURES = ["stock_level", "demand_actual", "demand_forecast", "days_of_supply"]

    def __init__(
        self, sequence_length: int = 90, forecast_horizon: int = 30
    ) -> None:
        self.sequence_length = sequence_length
        self.forecast_horizon = forecast_horizon
        self.model: Any = None
        self.scaler = _MinMaxScaler()
        self._is_trained = False

    # ------------------------------------------------------------------
    # Data preparation
    # ------------------------------------------------------------------

    def prepare_sequences(
        self, inventory_records: List[Dict[str, Any]]
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Convert a chronologically-sorted list of inventory dicts into
        windowed (X, y) arrays suitable for training.

        Returns
        -------
        X : ndarray of shape ``(n_samples, sequence_length, n_features)``
        y : ndarray of shape ``(n_samples, forecast_horizon)``
        """
        if len(inventory_records) < self.sequence_length + self.forecast_horizon:
            raise ValueError(
                f"Need at least {self.sequence_length + self.forecast_horizon} "
                f"records but got {len(inventory_records)}."
            )

        # Build raw matrix
        raw = np.array(
            [
                [
                    float(r.get("stock_level", 0)),
                    float(r.get("demand_actual", 0)),
                    float(r.get("demand_forecast", 0)),
                    float(r.get("days_of_supply", 0)),
                ]
                for r in inventory_records
            ],
            dtype=np.float64,
        )

        # Normalise
        normed = self.scaler.fit_transform(raw)

        # Create sliding windows
        X_list, y_list = [], []
        total = len(normed)
        for i in range(total - self.sequence_length - self.forecast_horizon + 1):
            X_list.append(normed[i : i + self.sequence_length])
            # Target = stock_level (col 0) for the next forecast_horizon days
            y_list.append(
                normed[
                    i + self.sequence_length : i + self.sequence_length + self.forecast_horizon,
                    0,
                ]
            )

        return np.array(X_list), np.array(y_list)

    # ------------------------------------------------------------------
    # Model building
    # ------------------------------------------------------------------

    def build_model(self) -> None:
        """Build a Keras Sequential model with two LSTM layers."""
        if not _TF_AVAILABLE:
            logger.warning("TensorFlow unavailable – skipping model build.")
            return

        n_features = len(self.INPUT_FEATURES)

        model = Sequential(
            [
                LSTM(
                    64,
                    return_sequences=True,
                    input_shape=(self.sequence_length, n_features),
                ),
                Dropout(0.2),
                LSTM(32, return_sequences=False),
                Dropout(0.2),
                Dense(self.forecast_horizon),
            ]
        )
        model.compile(optimizer="adam", loss="mse", metrics=["mae"])
        self.model = model
        logger.info("LSTM model built: %d params", model.count_params())

    # ------------------------------------------------------------------
    # Training
    # ------------------------------------------------------------------

    def train(
        self,
        X: np.ndarray,
        y: np.ndarray,
        epochs: int = 50,
        batch_size: int = 32,
    ) -> Dict[str, Any]:
        """
        Train the LSTM on prepared sequences.

        Returns
        -------
        dict with training history (loss, val_loss, etc.).
        """
        if not _TF_AVAILABLE:
            logger.warning(
                "TensorFlow unavailable – training skipped; using fallback."
            )
            self._is_trained = False
            return {"status": "skipped", "reason": "tensorflow_unavailable"}

        if self.model is None:
            self.build_model()

        early_stop = EarlyStopping(
            monitor="val_loss", patience=5, restore_best_weights=True
        )

        history = self.model.fit(
            X,
            y,
            epochs=epochs,
            batch_size=batch_size,
            validation_split=0.2,
            callbacks=[early_stop],
            verbose=0,
        )

        self._is_trained = True
        logger.info(
            "LSTM training complete – final val_loss: %.6f",
            history.history["val_loss"][-1],
        )

        return {
            "status": "trained",
            "epochs_run": len(history.history["loss"]),
            "final_loss": float(history.history["loss"][-1]),
            "final_val_loss": float(history.history["val_loss"][-1]),
        }

    # ------------------------------------------------------------------
    # Prediction
    # ------------------------------------------------------------------

    def predict(
        self, recent_sequence: List[Dict[str, Any]]
    ) -> Dict[str, Any]:
        """
        Predict the next ``forecast_horizon`` days of stock levels given the
        most recent ``sequence_length`` inventory records.

        Falls back to linear extrapolation if TensorFlow is unavailable or
        the model has not been trained.

        Returns
        -------
        dict with keys:
            predicted_stock : list[float]
            lower_bound     : list[float]
            upper_bound     : list[float]
        """
        if not _TF_AVAILABLE or not self._is_trained or self.model is None:
            return self._fallback_predict(recent_sequence)

        # Pad or trim to sequence_length
        records = recent_sequence[-self.sequence_length :]
        if len(records) < self.sequence_length:
            pad_count = self.sequence_length - len(records)
            records = [records[0]] * pad_count + records

        raw = np.array(
            [
                [
                    float(r.get("stock_level", 0)),
                    float(r.get("demand_actual", 0)),
                    float(r.get("demand_forecast", 0)),
                    float(r.get("days_of_supply", 0)),
                ]
                for r in records
            ],
            dtype=np.float64,
        )

        # Refit scaler on this sequence (keeps prediction self-contained)
        normed = self.scaler.fit_transform(raw)
        x_input = normed.reshape(1, self.sequence_length, len(self.INPUT_FEATURES))

        pred_normed = self.model.predict(x_input, verbose=0)[0]

        # Inverse-transform stock_level column
        predicted = self.scaler.inverse_transform_1d(pred_normed, col_idx=0)
        predicted = np.clip(predicted, 0, None)

        # Confidence bands: ±15 %
        lower = (predicted * 0.85).tolist()
        upper = (predicted * 1.15).tolist()

        return {
            "predicted_stock": predicted.tolist(),
            "lower_bound": lower,
            "upper_bound": upper,
        }

    def _fallback_predict(
        self, recent_sequence: List[Dict[str, Any]]
    ) -> Dict[str, Any]:
        """Simple linear extrapolation when LSTM is unavailable."""
        stocks = [float(r.get("stock_level", 0)) for r in recent_sequence[-30:]]
        if len(stocks) < 2:
            stocks = [0.0, 0.0]

        x = np.arange(len(stocks), dtype=np.float64)
        coeffs = np.polyfit(x, stocks, deg=1)  # slope, intercept

        future_x = np.arange(len(stocks), len(stocks) + self.forecast_horizon)
        predicted = np.polyval(coeffs, future_x)
        predicted = np.clip(predicted, 0, None)

        lower = (predicted * 0.85).tolist()
        upper = (predicted * 1.15).tolist()

        return {
            "predicted_stock": predicted.tolist(),
            "lower_bound": lower,
            "upper_bound": upper,
        }

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def save_model(self, path: str) -> None:
        """Save the trained Keras model to *path*."""
        if not _TF_AVAILABLE or self.model is None:
            logger.warning("No LSTM model to save (TF unavailable or untrained).")
            return
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        self.model.save(path)

        # Also persist scaler alongside
        import pickle
        scaler_path = path + ".scaler.pkl"
        with open(scaler_path, "wb") as fh:
            pickle.dump(self.scaler, fh)
        logger.info("LSTM model saved to %s", path)

    def load_model(self, path: str) -> None:
        """Load a previously saved Keras model from *path*."""
        if not _TF_AVAILABLE:
            logger.warning("TensorFlow unavailable – cannot load LSTM model.")
            return
        if not os.path.exists(path):
            raise FileNotFoundError(f"LSTM model not found at {path}")

        self.model = keras.models.load_model(path)
        self._is_trained = True

        scaler_path = path + ".scaler.pkl"
        if os.path.exists(scaler_path):
            import pickle
            with open(scaler_path, "rb") as fh:
                self.scaler = pickle.load(fh)
        logger.info("LSTM model loaded from %s", path)
