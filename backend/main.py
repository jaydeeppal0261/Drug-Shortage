"""
Drug Shortage Prediction System — FastAPI Backend.

Provides RESTful API endpoints for the prediction dashboard, drug analysis,
AI explanations, mitigation recommendations, and an AI chat interface.
Also serves the frontend static files.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any, Optional

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

# ---------------------------------------------------------------------------
# Path resolution — everything is relative to *this* file's directory
# ---------------------------------------------------------------------------
_BACKEND_DIR = Path(__file__).resolve().parent
_PROJECT_DIR = _BACKEND_DIR.parent
_DB_PATH = str(_BACKEND_DIR / "data" / "drug_shortage.db")
_FRONTEND_DIR = str(_PROJECT_DIR / "frontend")

# Ensure the project root is on sys.path so intra-package imports work when
# the server is started from any working directory.
if str(_PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(_PROJECT_DIR))

from backend.data.database import DrugShortageDB
from backend.agents.explanation_engine import ExplanationEngine
from backend.agents.mitigation_agent import MitigationAgent
from backend.agents.chat_agent import ChatAgent

# ---------------------------------------------------------------------------
# Application factory
# ---------------------------------------------------------------------------

app = FastAPI(
    title="Drug Shortage Prediction System",
    description="AI-powered prediction and mitigation of pharmaceutical drug shortages.",
    version="1.0.0",
)

# CORS — allow all origins during development
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ---------------------------------------------------------------------------
# Shared instances (created on startup)
# ---------------------------------------------------------------------------
db: DrugShortageDB | None = None
explanation_engine = ExplanationEngine()
mitigation_agent = MitigationAgent()
chat_agent: ChatAgent | None = None


@app.on_event("startup")
async def _startup() -> None:
    global db, chat_agent

    # Check if DB exists — if not, try to generate data + train models
    if not os.path.exists(_DB_PATH):
        print("[WARN] Database not found. Attempting to generate synthetic data...")
        try:
            from backend.data.generate_data import main as generate_all  # type: ignore[import-untyped]
            generate_all()
            print("[OK] Synthetic data generated.")
        except Exception as exc:
            print(f"[WARN] Data generation skipped: {exc}")

        try:
            from backend.models.ensemble import EnsemblePredictor  # type: ignore[import-untyped]
            ensemble = EnsemblePredictor(db_path=_DB_PATH)
            ensemble.predict_all_drugs()
            print("[OK] Initial predictions generated.")
        except Exception as exc:
            print(f"[WARN] Model prediction skipped: {exc}")

    db = DrugShortageDB(_DB_PATH)
    chat_agent = ChatAgent(_DB_PATH)
    print(f"[OK] Server started — DB at {_DB_PATH}")


# ---------------------------------------------------------------------------
# Pydantic models
# ---------------------------------------------------------------------------

class ChatRequest(BaseModel):
    message: str


# ---------------------------------------------------------------------------
# API Routes
# ---------------------------------------------------------------------------

# ---- Dashboard ----

@app.get("/api/dashboard/summary")
async def dashboard_summary() -> JSONResponse:
    """Executive dashboard statistics."""
    _require_db()
    try:
        summary = db.get_dashboard_summary()  # type: ignore[union-attr]
        return JSONResponse(content=summary)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


# ---- Drugs ----

@app.get("/api/drugs")
async def list_drugs(
    search: Optional[str] = Query(None),
    therapeutic_class: Optional[str] = Query(None),
    risk_tier: Optional[str] = Query(None),
    sort_by: Optional[str] = Query("shortage_probability"),
    limit: int = Query(50, ge=1, le=500),
    offset: int = Query(0, ge=0),
) -> JSONResponse:
    """List all drugs with prediction data, supporting filters and pagination."""
    _require_db()
    try:
        if search:
            drugs = db.search_drugs(search)  # type: ignore[union-attr]
        else:
            drugs = db.get_all_drugs()  # type: ignore[union-attr]

        # Enrich each drug with its latest prediction
        enriched: list[dict[str, Any]] = []
        for d in drugs:
            pred = None
            try:
                pred = db.get_latest_prediction(d["drug_id"])  # type: ignore[union-attr]
            except Exception:
                pass

            entry = {
                "drug_id": d["drug_id"],
                "generic_name": d.get("generic_name", ""),
                "brand_name": d.get("brand_name", ""),
                "therapeutic_class": d.get("therapeutic_class", ""),
                "manufacturer": d.get("manufacturer", ""),
                "shortage_status": d.get("shortage_status", ""),
                "shortage_probability": pred.get("shortage_probability", 0) if pred else 0,
                "risk_tier": pred.get("risk_tier", "Low") if pred else "Low",
                "days_of_supply": pred.get("days_until_shortage", None) if pred else None,
            }
            enriched.append(entry)

        # Filters
        if therapeutic_class:
            tc_lower = therapeutic_class.lower()
            enriched = [e for e in enriched if tc_lower in (e.get("therapeutic_class") or "").lower()]

        if risk_tier:
            enriched = [e for e in enriched if e.get("risk_tier", "").lower() == risk_tier.lower()]

        # Sort
        sort_field = sort_by if sort_by in ("shortage_probability", "generic_name", "risk_tier") else "shortage_probability"
        reverse = sort_field == "shortage_probability"
        enriched.sort(key=lambda e: e.get(sort_field, ""), reverse=reverse)

        total = len(enriched)
        page = enriched[offset: offset + limit]

        return JSONResponse(content={"drugs": page, "total": total})
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@app.get("/api/drugs/{drug_id}")
async def drug_detail(drug_id: int) -> JSONResponse:
    """Full drug detail with prediction and supply-chain summary."""
    _require_db()
    try:
        drug = db.get_drug(drug_id)  # type: ignore[union-attr]
        if not drug:
            raise HTTPException(status_code=404, detail=f"Drug {drug_id} not found")

        prediction = db.get_latest_prediction(drug_id)  # type: ignore[union-attr]
        supply_chain = db.get_supply_chain(drug_id, days=90)  # type: ignore[union-attr]

        sc_summary: dict[str, Any] = {}
        if supply_chain:
            lead_times = [r.get("lead_time_days", 0) for r in supply_chain if r.get("lead_time_days")]
            capacities = [r.get("manufacturing_capacity_pct", 0) for r in supply_chain if r.get("manufacturing_capacity_pct")]
            risk_scores = [r.get("geopolitical_risk_score", 0) for r in supply_chain if r.get("geopolitical_risk_score")]
            sc_summary = {
                "avg_lead_time": sum(lead_times) / len(lead_times) if lead_times else 0,
                "capacity_trend": sum(capacities[-5:]) / len(capacities[-5:]) if capacities else 0,
                "risk_score": sum(risk_scores) / len(risk_scores) if risk_scores else 0,
            }

        return JSONResponse(content={
            "drug": drug,
            "prediction": prediction,
            "supply_chain_summary": sc_summary,
        })
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


# ---- Explanations ----

@app.get("/api/drugs/{drug_id}/explanation")
async def drug_explanation(drug_id: int) -> JSONResponse:
    """AI-generated natural-language explanation for the drug's risk."""
    _require_db()
    try:
        drug = db.get_drug(drug_id)  # type: ignore[union-attr]
        if not drug:
            raise HTTPException(status_code=404, detail=f"Drug {drug_id} not found")

        prediction = db.get_latest_prediction(drug_id)  # type: ignore[union-attr]
        if not prediction:
            raise HTTPException(status_code=404, detail=f"No prediction for drug {drug_id}")

        supply_chain = db.get_supply_chain(drug_id, days=90)  # type: ignore[union-attr]
        inventory = db.get_inventory(drug_id, days=90)  # type: ignore[union-attr]

        explanation = explanation_engine.generate_explanation(prediction, drug, supply_chain, inventory)
        return JSONResponse(content=explanation)
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


# ---- Mitigation ----

@app.get("/api/drugs/{drug_id}/mitigation")
async def drug_mitigation(drug_id: int) -> JSONResponse:
    """AI-generated mitigation recommendations for the drug."""
    _require_db()
    try:
        drug = db.get_drug(drug_id)  # type: ignore[union-attr]
        if not drug:
            raise HTTPException(status_code=404, detail=f"Drug {drug_id} not found")

        prediction = db.get_latest_prediction(drug_id)  # type: ignore[union-attr]
        if not prediction:
            raise HTTPException(status_code=404, detail=f"No prediction for drug {drug_id}")

        supply_chain = db.get_supply_chain(drug_id, days=90)  # type: ignore[union-attr]
        inventory = db.get_inventory(drug_id, days=90)  # type: ignore[union-attr]

        explanation = explanation_engine.generate_explanation(prediction, drug, supply_chain, inventory)
        mitigation = mitigation_agent.generate_recommendations(prediction, drug, explanation)
        return JSONResponse(content=mitigation)
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


# ---- Forecast ----

@app.get("/api/drugs/{drug_id}/forecast")
async def drug_forecast(drug_id: int) -> JSONResponse:
    """30-day LSTM forecast for the drug."""
    _require_db()
    try:
        prediction = db.get_latest_prediction(drug_id)  # type: ignore[union-attr]
        if not prediction:
            raise HTTPException(status_code=404, detail=f"No prediction for drug {drug_id}")

        forecast = prediction.get("forecast_30d", [])
        # forecast_30d may be stored as a JSON string in the DB
        if isinstance(forecast, str):
            forecast = json.loads(forecast)

        return JSONResponse(content={"forecast": forecast})
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


# ---- Alerts ----

@app.get("/api/alerts")
async def get_alerts(
    limit: int = Query(50, ge=1, le=200),
    risk_tier: Optional[str] = Query(None),
) -> JSONResponse:
    """Active alerts sorted by severity."""
    _require_db()
    try:
        alerts = db.get_alerts(limit=limit)  # type: ignore[union-attr]

        if risk_tier:
            alerts = [a for a in alerts if (a.get("risk_tier") or "").lower() == risk_tier.lower()]

        return JSONResponse(content={"alerts": alerts})
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


# ---- Supply Chain ----

@app.get("/api/supply-chain/{drug_id}")
async def supply_chain(drug_id: int) -> JSONResponse:
    """Supply-chain records and summary for a drug."""
    _require_db()
    try:
        records = db.get_supply_chain(drug_id, days=90)  # type: ignore[union-attr]

        summary: dict[str, Any] = {}
        if records:
            lead_times = [r.get("lead_time_days", 0) for r in records if r.get("lead_time_days")]
            capacities = [r.get("manufacturing_capacity_pct", 0) for r in records if r.get("manufacturing_capacity_pct")]
            risk_scores = [r.get("geopolitical_risk_score", 0) for r in records if r.get("geopolitical_risk_score")]
            summary = {
                "avg_lead_time": sum(lead_times) / len(lead_times) if lead_times else 0,
                "capacity_trend": sum(capacities[-5:]) / len(capacities[-5:]) if capacities else 0,
                "risk_score": sum(risk_scores) / len(risk_scores) if risk_scores else 0,
            }

        return JSONResponse(content={"records": records, "summary": summary})
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


# ---- Chat ----

@app.post("/api/chat")
async def chat_endpoint(request: ChatRequest) -> JSONResponse:
    """AI chat interface."""
    if not chat_agent:
        raise HTTPException(status_code=503, detail="Chat agent not initialized")
    try:
        result = chat_agent.process_message(request.message)
        return JSONResponse(content=result)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@app.get("/api/therapeutic-classes")
async def therapeutic_classes() -> JSONResponse:
    """List all distinct therapeutic classes."""
    _require_db()
    try:
        drugs = db.get_all_drugs()  # type: ignore[union-attr]
        classes = sorted({d.get("therapeutic_class", "") for d in drugs if d.get("therapeutic_class")})
        return JSONResponse(content={"classes": classes})
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


# ---- Live openFDA Proxy ----

@app.get("/api/fda-shortages")
async def fda_shortages(limit: int = 25) -> JSONResponse:
    """Proxy live openFDA Drug Shortages."""
    import urllib.request
    import urllib.parse
    import json
    url = f"https://api.fda.gov/drug/shortages.json?limit={limit}"
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "DrugShield-Agent"})
        with urllib.request.urlopen(req, timeout=5) as response:
            data = json.loads(response.read().decode("utf-8"))
            results = data.get("results", [])
            formatted = []
            for item in results:
                formatted.append({
                    "generic_name": item.get("generic_name", "Unknown generic name"),
                    "brand_name": item.get("brand_name", "N/A"),
                    "manufacturer": item.get("company_name", "Unknown manufacturer"),
                    "therapeutic_class": item.get("therapeutic_category", ["Unclassified"])[0] if item.get("therapeutic_category") else "Unclassified",
                    "shortage_status": item.get("shortage_status", "Currently in Shortage"),
                    "shortage_reason": item.get("shortage_reason", "Manufacturing delay"),
                    "ndc_code": item.get("products", [{}])[0].get("ndc", "N/A") if item.get("products") else "N/A",
                })
            return JSONResponse(content={"drugs": formatted, "total": len(formatted), "is_mock": False})
    except Exception as exc:
        # Fallback to simulated live openFDA data if network fails
        mock_fda = [
            {"generic_name": "Piperacillin and Tazobactam Injection", "brand_name": "Zosyn", "manufacturer": "Pfizer", "therapeutic_class": "Antibiotics", "shortage_status": "Currently in Shortage", "shortage_reason": "Requirements related to GMP compliance", "ndc_code": "00409-7965-02"},
            {"generic_name": "Amoxicillin Oral Suspension", "brand_name": "Amoxil", "manufacturer": "Teva Pharmaceuticals", "therapeutic_class": "Antibiotics", "shortage_status": "Currently in Shortage", "shortage_reason": "Demand increase", "ndc_code": "00093-4160-73"},
            {"generic_name": "Cisplatin Injection", "brand_name": "Platinol", "manufacturer": "Accord Healthcare", "therapeutic_class": "Oncology", "shortage_status": "Currently in Shortage", "shortage_reason": "Requirements related to GMP compliance", "ndc_code": "16729-0288-11"},
            {"generic_name": "Albuterol Sulfate Inhalation Aerosol", "brand_name": "ProAir HFA", "manufacturer": "Teva Respiratory", "therapeutic_class": "Respiratory", "shortage_status": "Resolved", "shortage_reason": "Regulatory delay", "ndc_code": "00093-3174-31"},
            {"generic_name": "Epinephrine Injection", "brand_name": "Adrenaclick", "manufacturer": "Amneal Pharmaceuticals", "therapeutic_class": "Cardiovascular", "shortage_status": "Currently in Shortage", "shortage_reason": "Discontinuation of manufacture", "ndc_code": "54868-5423-0"}
        ]
        return JSONResponse(content={"drugs": mock_fda, "total": len(mock_fda), "is_mock": True, "error": str(exc)})


# ---- Supply Chain D3 Graph ----

@app.get("/api/supply-chain/graph/{drug_id}")
async def supply_chain_graph(drug_id: int) -> JSONResponse:
    """Generate supply chain nodes and links for D3 node graph visualization."""
    _require_db()
    try:
        drug = db.get_drug(drug_id)  # type: ignore[union-attr]
        if not drug:
            raise HTTPException(status_code=404, detail="Drug not found")
        
        records = db.get_supply_chain(drug_id, days=90)  # type: ignore[union-attr]
        latest = records[-1] if records else {}
        
        mfr = drug.get("manufacturer", "Primary Plant")
        api_country = drug.get("api_source_country", "Global Source")
        
        mfg_cap = latest.get("manufacturing_capacity_pct", 85.0)
        raw_avail = latest.get("raw_material_availability", 90.0)
        ship_delay = latest.get("shipping_delay_days", 1.5)
        geo_risk = latest.get("geopolitical_risk_score", 0.15)
        
        nodes = [
            {"id": "API", "name": f"API Supplier ({api_country})", "type": "api", "val": 40, "details": f"Raw Material Availability: {raw_avail}%, Geopolitical Risk: {geo_risk}"},
            {"id": "MFG", "name": f"{mfr} Plant", "type": "mfg", "val": 50, "details": f"Operating Capacity: {mfg_cap}%, Quality Score: {latest.get('quality_compliance_score', 95)}%"},
            {"id": "DIST", "name": "Global Logistics Hub", "type": "dist", "val": 30, "details": f"Avg Shipping Delay: {ship_delay} days"},
            {"id": "FAC1", "name": "Metro Health Center (Primary)", "type": "hospital", "val": 25, "details": "Stock Level: 2,400 units, Demand: 120/day"},
            {"id": "FAC2", "name": "St. Jude Pharmacy", "type": "hospital", "val": 20, "details": "Stock Level: 450 units, Demand: 30/day"},
            {"id": "FAC3", "name": "Regional Medical Depot", "type": "hospital", "val": 35, "details": "Stock Level: 8,900 units, Demand: 450/day"},
        ]
        
        links = [
            {"source": "API", "target": "MFG", "type": "supply", "speed": 4},
            {"source": "MFG", "target": "DIST", "type": "transport", "speed": max(1, 10 - int(ship_delay))},
            {"source": "DIST", "target": "FAC1", "type": "delivery", "speed": 8},
            {"source": "DIST", "target": "FAC2", "type": "delivery", "speed": 6},
            {"source": "DIST", "target": "FAC3", "type": "delivery", "speed": 9},
        ]
        
        return JSONResponse(content={"nodes": nodes, "links": links})
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


# ---- Procurement Actions ----

@app.post("/api/procurement/auto-po/{drug_id}")
async def auto_po(drug_id: int) -> JSONResponse:
    """Generate an automated purchase order draft for a high-risk drug."""
    _require_db()
    import random
    try:
        drug = db.get_drug(drug_id)  # type: ignore[union-attr]
        if not drug:
            raise HTTPException(status_code=404, detail="Drug not found")
            
        pred = db.get_latest_prediction(drug_id)  # type: ignore[union-attr]
        prob = pred.get("shortage_probability", 0.0) if pred else 0.0
        
        avg_demand = 1500  # typical weekly demand
        order_qty = int(avg_demand * 4 * (1.0 + prob))
        
        po_draft = {
            "po_number": f"PO-2026-{drug_id:04d}-{random.randint(1000, 9999)}",
            "drug_name": drug.get("generic_name"),
            "ndc": drug.get("ndc_code"),
            "vendor": drug.get("manufacturer"),
            "suggested_quantity": order_qty,
            "unit_price": round(random.uniform(5.50, 45.00), 2),
            "total_cost": 0.0,
            "urgency": "High" if prob >= 0.50 else "Standard",
            "rationale": f"Shortage risk is {int(prob*100)}%. Lead times are projected to increase.",
            "delivery_timeline": "5-7 business days (Expedited)" if prob >= 0.75 else "14 business days"
        }
        po_draft["total_cost"] = round(po_draft["suggested_quantity"] * po_draft["unit_price"], 2)
        
        return JSONResponse(content=po_draft)
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@app.get("/api/procurement/redistribution/{drug_id}")
async def redistribution(drug_id: int) -> JSONResponse:
    """Query nearby/partner facilities for excess inventory to coordinate stock sharing."""
    _require_db()
    try:
        drug = db.get_drug(drug_id)  # type: ignore[union-attr]
        if not drug:
            raise HTTPException(status_code=404, detail="Drug not found")
            
        facilities = [
            {"facility_name": "Valley Care Hospital", "distance_miles": 12, "stock_level": 5500, "days_of_supply": 45.0, "status": "Excess", "available_to_transfer": 2000},
            {"facility_name": "Mercy Medical Center", "distance_miles": 24, "stock_level": 8200, "days_of_supply": 60.0, "status": "Excess", "available_to_transfer": 3500},
            {"facility_name": "Children's Clinic North", "distance_miles": 7, "stock_level": 250, "days_of_supply": 10.0, "status": "Deficit", "available_to_transfer": 0},
            {"facility_name": "County General Pharmacy", "distance_miles": 18, "stock_level": 1200, "days_of_supply": 15.0, "status": "Balanced", "available_to_transfer": 0}
        ]
        return JSONResponse(content={"facilities": facilities, "suggested_transfer_qty": 2500})
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


# ---------------------------------------------------------------------------
# Static frontend serving
# ---------------------------------------------------------------------------

# Mount frontend static files — must be AFTER API routes so /api/* takes priority
if os.path.isdir(_FRONTEND_DIR):
    app.mount("/static", StaticFiles(directory=_FRONTEND_DIR), name="static-explicit")

    @app.get("/")
    async def serve_index() -> FileResponse:
        index_path = os.path.join(_FRONTEND_DIR, "index.html")
        if os.path.exists(index_path):
            return FileResponse(index_path)
        raise HTTPException(status_code=404, detail="Frontend not found")

    # Catch-all for SPA routing — serve index.html for any unmatched path
    app.mount("/", StaticFiles(directory=_FRONTEND_DIR, html=True), name="frontend")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _require_db() -> None:
    if db is None:
        raise HTTPException(status_code=503, detail="Database not initialized. Please restart the server.")


# ---------------------------------------------------------------------------
# Direct execution
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "backend.main:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
        reload_dirs=[str(_BACKEND_DIR)],
    )
