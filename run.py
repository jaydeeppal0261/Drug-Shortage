#!/usr/bin/env python3
"""
Drug Shortage Prediction System — Launcher Script.

Checks dependencies, generates data if needed, trains models,
runs predictions, and starts the FastAPI server.
"""

from __future__ import annotations

import os
import subprocess
import sys
import time
import webbrowser
from pathlib import Path

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent
BACKEND_DIR = PROJECT_ROOT / "backend"
DB_PATH = BACKEND_DIR / "data" / "drug_shortage.db"
REQUIREMENTS = BACKEND_DIR / "requirements.txt"

# ---------------------------------------------------------------------------
# Console colours (ANSI — works on Windows 10+ with VT enabled)
# ---------------------------------------------------------------------------
_RESET = "\033[0m"
_BOLD = "\033[1m"
_GREEN = "\033[92m"
_YELLOW = "\033[93m"
_RED = "\033[91m"
_CYAN = "\033[96m"
_MAGENTA = "\033[95m"


def _banner() -> None:
    print(f"""
{_CYAN}{_BOLD}+------------------------------------------------------+
|       Drug Shortage Prediction System                |
|       AI-Powered Analytics Dashboard                 |
+------------------------------------------------------+{_RESET}
""")


def _step(msg: str) -> None:
    print(f"  {_CYAN}>{_RESET} {msg}")


def _ok(msg: str) -> None:
    print(f"  {_GREEN}[OK]{_RESET} {msg}")


def _warn(msg: str) -> None:
    print(f"  {_YELLOW}[WARN]{_RESET} {msg}")


def _err(msg: str) -> None:
    print(f"  {_RED}[ERR]{_RESET} {msg}")


def _heading(msg: str) -> None:
    print(f"\n{_MAGENTA}{_BOLD}{'-' * 56}")
    print(f"  {msg}")
    print(f"{'-' * 56}{_RESET}\n")


# ---------------------------------------------------------------------------
# Step 1 — Check / install requirements
# ---------------------------------------------------------------------------
def check_requirements() -> None:
    _heading("Step 1 / 5 — Checking Python Dependencies")

    if not REQUIREMENTS.exists():
        _warn("requirements.txt not found — skipping dependency check.")
        return

    # Read required packages
    with open(REQUIREMENTS) as f:
        packages = [
            line.strip().split(">=")[0].split("==")[0].split("[")[0]
            for line in f
            if line.strip() and not line.startswith("#")
        ]

    missing: list[str] = []
    for pkg in packages:
        try:
            __import__(pkg.replace("-", "_"))
        except ImportError:
            missing.append(pkg)

    if not missing:
        _ok("All dependencies are installed.")
        return

    _warn(f"Missing packages: {', '.join(missing)}")
    _step("Installing from requirements.txt …")

    try:
        subprocess.check_call(
            [sys.executable, "-m", "pip", "install", "-r", str(REQUIREMENTS), "-q"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        _ok("Dependencies installed successfully.")
    except subprocess.CalledProcessError:
        _err("Failed to install dependencies. Please run manually:")
        _err(f"  pip install -r {REQUIREMENTS}")
        sys.exit(1)


# ---------------------------------------------------------------------------
# Step 2 — Generate synthetic data
# ---------------------------------------------------------------------------
def generate_data() -> None:
    _heading("Step 2 / 5 — Generating Synthetic Data")

    if DB_PATH.exists():
        _ok(f"Database already exists at {DB_PATH}")
        return

    _step("Database not found — generating synthetic data …")

    # Ensure the data directory exists
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)

    try:
        # Add project root to path so imports work
        if str(PROJECT_ROOT) not in sys.path:
            sys.path.insert(0, str(PROJECT_ROOT))

        from backend.data.generate_data import main as generate_all  # type: ignore[import-untyped]
        generate_all()
        _ok("Synthetic data generated successfully.")
    except ImportError:
        _warn("Data generation module not found (backend.data.generate_data).")
        _warn("Please create the database manually or add the generation script.")
    except Exception as exc:
        _err(f"Data generation failed: {exc}")


# ---------------------------------------------------------------------------
# Step 3 — Train models
# ---------------------------------------------------------------------------
def train_models() -> None:
    _heading("Step 3 / 5 — Checking / Training Models")

    model_dir = BACKEND_DIR / "models" / "saved"
    if model_dir.exists() and any(model_dir.iterdir()):
        _ok("Trained models found — skipping training.")
        return

    _step("No trained models found — training ensemble …")
    try:
        if str(PROJECT_ROOT) not in sys.path:
            sys.path.insert(0, str(PROJECT_ROOT))

        from backend.models.ensemble import EnsemblePredictor  # type: ignore[import-untyped]
        ensemble = EnsemblePredictor(db_path=str(DB_PATH))

        # Some ensembles expose a train method
        if hasattr(ensemble, "train"):
            ensemble.train()
            _ok("Models trained successfully.")
        else:
            _ok("Ensemble loaded (no explicit training step required).")
    except ImportError:
        _warn("Ensemble module not found (backend.models.ensemble).")
    except Exception as exc:
        _warn(f"Model training skipped: {exc}")


# ---------------------------------------------------------------------------
# Step 4 — Run predictions
# ---------------------------------------------------------------------------
def run_predictions() -> None:
    _heading("Step 4 / 5 — Running Predictions")

    if not DB_PATH.exists():
        _warn("Database not found — cannot run predictions.")
        return

    try:
        if str(PROJECT_ROOT) not in sys.path:
            sys.path.insert(0, str(PROJECT_ROOT))

        from backend.models.ensemble import EnsemblePredictor  # type: ignore[import-untyped]
        ensemble = EnsemblePredictor(db_path=str(DB_PATH))
        _step("Generating predictions for all drugs …")
        ensemble.predict_all_drugs()
        _ok("Predictions saved to database.")
    except ImportError:
        _warn("Ensemble module not available — predictions skipped.")
    except Exception as exc:
        _warn(f"Prediction step skipped: {exc}")


# ---------------------------------------------------------------------------
# Step 5 — Start server
# ---------------------------------------------------------------------------
def start_server() -> None:
    _heading("Step 5 / 5 — Starting FastAPI Server")

    url = "http://localhost:8000"
    _step(f"Starting server at {_BOLD}{url}{_RESET}")
    _step("Press Ctrl+C to stop.\n")

    # Open browser after a short delay
    def _open_browser() -> None:
        time.sleep(2)
        webbrowser.open(url)

    import threading
    threading.Thread(target=_open_browser, daemon=True).start()

    try:
        import uvicorn
        uvicorn.run(
            "backend.main:app",
            host="0.0.0.0",
            port=8000,
            reload=False,
            log_level="info",
        )
    except KeyboardInterrupt:
        print(f"\n{_GREEN}Server stopped.{_RESET}")
    except Exception as exc:
        _err(f"Server failed to start: {exc}")
        _err("Try running directly: python -m uvicorn backend.main:app --port 8000")
        sys.exit(1)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main() -> None:
    # Enable ANSI colours on Windows
    if sys.platform == "win32":
        os.system("")  # Enables VT100 escape sequences on Windows 10+

    _banner()

    check_requirements()
    generate_data()
    train_models()
    run_predictions()
    start_server()


if __name__ == "__main__":
    main()
