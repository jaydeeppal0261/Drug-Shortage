# Drug Shortage Prediction System

> AI-powered prediction and mitigation of pharmaceutical drug shortages using ensemble machine learning, LSTM forecasting, and intelligent agents.

---

## 🏗️ Architecture

```mermaid
graph TB
    subgraph Frontend["Frontend (Static HTML/JS)"]
        UI["Dashboard UI"]
        Chat["AI Chat Interface"]
    end

    subgraph API["FastAPI Backend"]
        Router["API Router"]
        CORS["CORS Middleware"]
    end

    subgraph Agents["AI Agents"]
        EE["Explanation Engine"]
        MA["Mitigation Agent"]
        CA["Chat Agent"]
    end

    subgraph Models["ML Models"]
        XGB["XGBoost Classifier"]
        LSTM["LSTM Forecaster"]
        ENS["Ensemble Predictor"]
    end

    subgraph Data["Data Layer"]
        DB["SQLite Database"]
        DG["Synthetic Data Generator"]
    end

    UI --> Router
    Chat --> Router
    Router --> EE
    Router --> MA
    Router --> CA
    CA --> EE
    CA --> MA
    Router --> ENS
    ENS --> XGB
    ENS --> LSTM
    ENS --> DB
    EE --> DB
    MA --> DB
    DG --> DB
```

## 📁 Project Structure

```
Drug Shortage Prediction System/
├── run.py                          # One-click launcher
├── README.md                       # This file
├── backend/
│   ├── main.py                     # FastAPI application
│   ├── requirements.txt            # Python dependencies
│   ├── agents/
│   │   ├── __init__.py
│   │   ├── explanation_engine.py   # Natural-language explanations
│   │   ├── mitigation_agent.py     # Mitigation recommendations
│   │   └── chat_agent.py          # Conversational AI interface
│   ├── data/
│   │   ├── database.py             # Database access layer
│   │   ├── generate_data.py        # Synthetic data generator
│   │   └── drug_shortage.db        # SQLite database (generated)
│   └── models/
│       ├── ensemble.py             # Ensemble predictor
│       └── saved/                  # Trained model artifacts
└── frontend/
    ├── index.html                  # Main dashboard page
    ├── styles.css                  # Stylesheet
    └── app.js                      # Frontend JavaScript
```

## 🚀 Quick Start

### Prerequisites

- **Python 3.10+** (3.11 or 3.12 recommended)
- **pip** (Python package manager)

### One-Click Launch

```bash
cd "Drug Shortage Prediction System"
python run.py
```

The launcher will:
1. ✅ Check and install Python dependencies
2. ✅ Generate synthetic data if the database doesn't exist
3. ✅ Train ML models if not already trained
4. ✅ Run predictions for all monitored drugs
5. ✅ Start the server and open http://localhost:8000

### Manual Setup

```bash
# Install dependencies
pip install -r backend/requirements.txt

# Start the server
python -m uvicorn backend.main:app --host 0.0.0.0 --port 8000 --reload
```

Then open http://localhost:8000 in your browser.

---

## 📡 API Documentation

### Dashboard

| Method | Endpoint | Description |
|--------|----------|-------------|
| `GET` | `/api/dashboard/summary` | Executive dashboard statistics |

**Response:**
```json
{
  "total_drugs": 50,
  "active_shortages": 8,
  "critical_alerts": 3,
  "avg_risk_score": 0.42,
  "risk_distribution": {"Critical": 3, "High": 7, "Medium": 15, "Low": 25},
  "top_at_risk_drugs": [{"drug_id": 1, "drug_name": "...", "shortage_probability": 0.85, "risk_tier": "Critical"}]
}
```

### Drugs

| Method | Endpoint | Description |
|--------|----------|-------------|
| `GET` | `/api/drugs` | List all drugs with predictions |
| `GET` | `/api/drugs/{drug_id}` | Full drug detail |
| `GET` | `/api/drugs/{drug_id}/explanation` | AI explanation |
| `GET` | `/api/drugs/{drug_id}/mitigation` | Mitigation recommendations |
| `GET` | `/api/drugs/{drug_id}/forecast` | 30-day LSTM forecast |

**Query parameters for `/api/drugs`:**
- `search` — text search by drug name
- `therapeutic_class` — filter by class
- `risk_tier` — filter by risk tier (Critical/High/Medium/Low)
- `sort_by` — sort field (default: shortage_probability)
- `limit` / `offset` — pagination

### Alerts

| Method | Endpoint | Description |
|--------|----------|-------------|
| `GET` | `/api/alerts` | Active alerts sorted by severity |

**Query parameters:**
- `limit` — max alerts (default: 50)
- `risk_tier` — filter by tier

### Supply Chain

| Method | Endpoint | Description |
|--------|----------|-------------|
| `GET` | `/api/supply-chain/{drug_id}` | Supply chain data + summary |

### AI Chat

| Method | Endpoint | Description |
|--------|----------|-------------|
| `POST` | `/api/chat` | Send a message to the AI assistant |

**Request body:**
```json
{"message": "What drugs are at critical risk?"}
```

**Response:**
```json
{
  "response": "## 🚨 Critical Risk Drugs\n...",
  "data": {"alerts": [...]},
  "suggestions": ["Tell me about Amoxicillin", "Show me the dashboard"]
}
```

### Other

| Method | Endpoint | Description |
|--------|----------|-------------|
| `GET` | `/api/therapeutic-classes` | List all therapeutic classes |

---

## 🤖 AI Agents

### Explanation Engine
Generates natural-language explanations from prediction data using rule-based templates. Produces professional prose that references specific data points.

**Example output:**
> *"Amoxicillin 500mg (NDC: 0078-0234-05) has a 72% probability of shortage in the next 30 days. The primary driver is a 45% increase in supplier lead time (from 14.0 to 20.3 days), combined with a 23% spike in seasonal demand. Manufacturing capacity at Teva Pharmaceuticals has dropped to 67% due to facility maintenance."*

### Mitigation Agent
Generates context-aware recommendations tailored to the drug's risk tier:
- **Critical** → Emergency sourcing, conservation protocols, regulatory notification
- **High** → Alternative sourcing, safety stock increase, substitution planning
- **Medium** → Monitoring, pre-ordering, demand forecast review
- **Low** → Routine monitoring, supplier relationship management

Includes a built-in knowledge base of therapeutic alternatives (e.g., Amoxicillin → Augmentin, Cephalexin, Azithromycin).

### Chat Agent
Conversational interface that understands natural-language queries:
- *"What drugs are at risk of shortage?"*
- *"Tell me about Amoxicillin"*
- *"What should we do about Drug X?"*
- *"Show me critical alerts"*
- *"Dashboard summary"*

---

## 🔧 Technology Stack

| Layer | Technology |
|-------|-----------|
| **Backend** | Python 3.10+, FastAPI, Uvicorn |
| **ML Models** | XGBoost, scikit-learn, TensorFlow/Keras (LSTM) |
| **Explainability** | SHAP, Rule-based NLG |
| **Database** | SQLite |
| **Frontend** | HTML5, CSS3, JavaScript |
| **Data Science** | pandas, NumPy |

---

## ✨ Features

- 📊 **Executive Dashboard** — Real-time risk overview with distribution charts
- 🔮 **Ensemble Predictions** — XGBoost + LSTM for accurate shortage forecasting
- 📈 **30-Day Forecasts** — Time-series stock-level projections with confidence intervals
- 🧠 **AI Explanations** — Natural-language risk factor analysis
- 🛡️ **Mitigation Strategies** — Actionable, prioritized recommendations
- 💬 **AI Chat** — Conversational interface for natural-language queries
- 🚨 **Alert System** — Severity-ranked alerts for at-risk drugs
- 💊 **Therapeutic Alternatives** — Built-in alternative drug knowledge base
- 🔍 **Drug Search** — Full-text search across all monitored drugs
- 📱 **Responsive UI** — Works on desktop and tablet

---

## 📊 Database Schema

| Table | Key Columns |
|-------|------------|
| `drugs` | drug_id, ndc_code, generic_name, brand_name, therapeutic_class, manufacturer, shortage_status |
| `supply_chain` | drug_id, date, lead_time_days, manufacturing_capacity_pct, geopolitical_risk_score |
| `inventory` | drug_id, date, stock_level, demand_actual, days_of_supply |
| `predictions` | drug_id, prediction_date, shortage_probability, risk_tier, confidence_score, forecast_30d |

---

## 📄 License

This project is for educational and demonstration purposes.
