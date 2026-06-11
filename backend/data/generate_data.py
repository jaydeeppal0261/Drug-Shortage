"""
Synthetic data generator for the Drug Shortage Prediction System.

Generates realistic pharmaceutical data including drugs, supply chain records,
and inventory records with embedded patterns that simulate real-world shortage
dynamics (seasonal demand spikes, single-source dependencies, lead time
increases correlated with shortages, manufacturing capacity drops, etc.).

Usage:
    python -m backend.data.generate_data
"""

import os
import sqlite3
import json
import random
from datetime import datetime, timedelta
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
DB_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)))
DB_PATH = os.path.join(DB_DIR, "drug_shortage.db")

THERAPEUTIC_CLASSES = [
    "Antibiotics",
    "Cardiovascular",
    "Oncology",
    "CNS/Neurology",
    "Analgesics/Anesthetics",
    "Respiratory",
    "Endocrine",
    "Immunology",
    "Gastrointestinal",
    "Hematology",
]

MANUFACTURERS = [
    "Teva Pharmaceutical",
    "Pfizer Inc.",
    "Mylan N.V.",
    "Novartis AG",
    "Sun Pharma",
    "Aurobindo Pharma",
    "Cipla Ltd.",
    "Dr. Reddy's Labs",
    "Hikma Pharmaceuticals",
    "Fresenius Kabi",
    "Baxter International",
    "Sandoz",
    "Amneal Pharmaceuticals",
    "Lupin Ltd.",
    "Apotex Inc.",
    "Zydus Cadila",
    "Glenmark Pharma",
    "Torrent Pharmaceuticals",
    "Jubilant Pharma",
    "Par Pharmaceutical",
]

API_SOURCE_COUNTRIES = [
    "India",
    "China",
    "United States",
    "Ireland",
    "Germany",
    "Italy",
    "Israel",
    "Japan",
    "Switzerland",
    "Puerto Rico",
]

DOSAGE_FORMS = [
    "Tablet",
    "Capsule",
    "Injectable",
    "Oral Solution",
    "Powder for Injection",
    "Topical Cream",
    "Ophthalmic Solution",
    "Inhalation Aerosol",
    "Suppository",
    "Transdermal Patch",
]

ROUTES = [
    "Oral",
    "Intravenous",
    "Intramuscular",
    "Subcutaneous",
    "Topical",
    "Inhalation",
    "Ophthalmic",
    "Rectal",
]

SHORTAGE_REASONS = [
    "Manufacturing delay",
    "Active ingredient shortage",
    "Increased demand",
    "Quality/GMP issues",
    "Regulatory action",
    "Natural disaster",
    "Shipping/logistics disruption",
    "Raw material shortage",
    "Discontinued by manufacturer",
    "Capacity constraints",
]

# ---------------------------------------------------------------------------
# Realistic drug names by therapeutic class
# ---------------------------------------------------------------------------
DRUG_NAMES: Dict[str, List[Tuple[str, str]]] = {
    "Antibiotics": [
        ("Amoxicillin", "Amoxil"),
        ("Azithromycin", "Zithromax"),
        ("Ciprofloxacin", "Cipro"),
        ("Doxycycline", "Vibramycin"),
        ("Levofloxacin", "Levaquin"),
        ("Metronidazole", "Flagyl"),
        ("Cephalexin", "Keflex"),
        ("Clindamycin", "Cleocin"),
        ("Trimethoprim-Sulfamethoxazole", "Bactrim"),
        ("Nitrofurantoin", "Macrobid"),
        ("Vancomycin", "Vancocin"),
        ("Meropenem", "Merrem"),
        ("Piperacillin-Tazobactam", "Zosyn"),
        ("Ceftriaxone", "Rocephin"),
        ("Ampicillin-Sulbactam", "Unasyn"),
        ("Linezolid", "Zyvox"),
        ("Daptomycin", "Cubicin"),
        ("Cefazolin", "Ancef"),
        ("Gentamicin", "Garamycin"),
        ("Tobramycin", "Tobrex"),
    ],
    "Cardiovascular": [
        ("Lisinopril", "Zestril"),
        ("Amlodipine", "Norvasc"),
        ("Metoprolol", "Lopressor"),
        ("Losartan", "Cozaar"),
        ("Atorvastatin", "Lipitor"),
        ("Simvastatin", "Zocor"),
        ("Warfarin", "Coumadin"),
        ("Clopidogrel", "Plavix"),
        ("Furosemide", "Lasix"),
        ("Hydrochlorothiazide", "Microzide"),
        ("Carvedilol", "Coreg"),
        ("Valsartan", "Diovan"),
        ("Diltiazem", "Cardizem"),
        ("Amiodarone", "Cordarone"),
        ("Digoxin", "Lanoxin"),
        ("Spironolactone", "Aldactone"),
        ("Enalapril", "Vasotec"),
        ("Rosuvastatin", "Crestor"),
        ("Propranolol", "Inderal"),
        ("Nifedipine", "Procardia"),
    ],
    "Oncology": [
        ("Cisplatin", "Platinol"),
        ("Carboplatin", "Paraplatin"),
        ("Paclitaxel", "Taxol"),
        ("Doxorubicin", "Adriamycin"),
        ("Fluorouracil", "Adrucil"),
        ("Methotrexate", "Trexall"),
        ("Cyclophosphamide", "Cytoxan"),
        ("Vincristine", "Oncovin"),
        ("Etoposide", "VePesid"),
        ("Irinotecan", "Camptosar"),
        ("Gemcitabine", "Gemzar"),
        ("Docetaxel", "Taxotere"),
        ("Bleomycin", "Blenoxane"),
        ("Oxaliplatin", "Eloxatin"),
        ("Leucovorin", "Wellcovorin"),
        ("Ifosfamide", "Ifex"),
        ("Cytarabine", "Cytosar-U"),
        ("Dacarbazine", "DTIC-Dome"),
        ("Temozolomide", "Temodar"),
        ("Capecitabine", "Xeloda"),
    ],
    "CNS/Neurology": [
        ("Sertraline", "Zoloft"),
        ("Fluoxetine", "Prozac"),
        ("Escitalopram", "Lexapro"),
        ("Gabapentin", "Neurontin"),
        ("Pregabalin", "Lyrica"),
        ("Duloxetine", "Cymbalta"),
        ("Venlafaxine", "Effexor"),
        ("Bupropion", "Wellbutrin"),
        ("Alprazolam", "Xanax"),
        ("Lorazepam", "Ativan"),
        ("Diazepam", "Valium"),
        ("Levetiracetam", "Keppra"),
        ("Lamotrigine", "Lamictal"),
        ("Carbamazepine", "Tegretol"),
        ("Topiramate", "Topamax"),
        ("Quetiapine", "Seroquel"),
        ("Risperidone", "Risperdal"),
        ("Aripiprazole", "Abilify"),
        ("Donepezil", "Aricept"),
        ("Sumatriptan", "Imitrex"),
    ],
    "Analgesics/Anesthetics": [
        ("Acetaminophen", "Tylenol"),
        ("Ibuprofen", "Advil"),
        ("Naproxen", "Aleve"),
        ("Morphine", "MS Contin"),
        ("Hydrocodone-Acetaminophen", "Vicodin"),
        ("Oxycodone", "OxyContin"),
        ("Fentanyl", "Duragesic"),
        ("Tramadol", "Ultram"),
        ("Ketorolac", "Toradol"),
        ("Lidocaine", "Xylocaine"),
        ("Bupivacaine", "Marcaine"),
        ("Propofol", "Diprivan"),
        ("Ketamine", "Ketalar"),
        ("Midazolam", "Versed"),
        ("Succinylcholine", "Anectine"),
        ("Rocuronium", "Zemuron"),
        ("Celecoxib", "Celebrex"),
        ("Meloxicam", "Mobic"),
        ("Diclofenac", "Voltaren"),
        ("Hydromorphone", "Dilaudid"),
    ],
    "Respiratory": [
        ("Albuterol", "ProAir"),
        ("Fluticasone", "Flovent"),
        ("Budesonide", "Pulmicort"),
        ("Montelukast", "Singulair"),
        ("Ipratropium", "Atrovent"),
        ("Tiotropium", "Spiriva"),
        ("Fluticasone-Salmeterol", "Advair"),
        ("Prednisone", "Deltasone"),
        ("Dexamethasone", "Decadron"),
        ("Theophylline", "Theo-24"),
        ("Guaifenesin", "Mucinex"),
        ("Dextromethorphan", "Delsym"),
        ("Benzonatate", "Tessalon"),
        ("Cetirizine", "Zyrtec"),
        ("Loratadine", "Claritin"),
        ("Fexofenadine", "Allegra"),
        ("Pseudoephedrine", "Sudafed"),
        ("Fluticasone-Vilanterol", "Breo"),
        ("Mometasone", "Asmanex"),
        ("Cromolyn", "Intal"),
    ],
    "Endocrine": [
        ("Metformin", "Glucophage"),
        ("Insulin Glargine", "Lantus"),
        ("Insulin Lispro", "Humalog"),
        ("Glipizide", "Glucotrol"),
        ("Levothyroxine", "Synthroid"),
        ("Sitagliptin", "Januvia"),
        ("Empagliflozin", "Jardiance"),
        ("Pioglitazone", "Actos"),
        ("Glimepiride", "Amaryl"),
        ("Canagliflozin", "Invokana"),
        ("Liraglutide", "Victoza"),
        ("Semaglutide", "Ozempic"),
        ("Dulaglutide", "Trulicity"),
        ("Methimazole", "Tapazole"),
        ("Propylthiouracil", "PTU"),
        ("Desmopressin", "DDAVP"),
        ("Hydrocortisone", "Cortef"),
        ("Fludrocortisone", "Florinef"),
        ("Glyburide", "DiaBeta"),
        ("Acarbose", "Precose"),
    ],
    "Immunology": [
        ("Adalimumab", "Humira"),
        ("Infliximab", "Remicade"),
        ("Etanercept", "Enbrel"),
        ("Rituximab", "Rituxan"),
        ("Tocilizumab", "Actemra"),
        ("Azathioprine", "Imuran"),
        ("Mycophenolate", "CellCept"),
        ("Tacrolimus", "Prograf"),
        ("Cyclosporine", "Sandimmune"),
        ("Hydroxychloroquine", "Plaquenil"),
        ("Sulfasalazine", "Azulfidine"),
        ("Leflunomide", "Arava"),
        ("Tofacitinib", "Xeljanz"),
        ("Baricitinib", "Olumiant"),
        ("Upadacitinib", "Rinvoq"),
        ("Secukinumab", "Cosentyx"),
        ("Ustekinumab", "Stelara"),
        ("Vedolizumab", "Entyvio"),
        ("Abatacept", "Orencia"),
        ("Belimumab", "Benlysta"),
    ],
    "Gastrointestinal": [
        ("Omeprazole", "Prilosec"),
        ("Pantoprazole", "Protonix"),
        ("Esomeprazole", "Nexium"),
        ("Lansoprazole", "Prevacid"),
        ("Famotidine", "Pepcid"),
        ("Ranitidine", "Zantac"),
        ("Ondansetron", "Zofran"),
        ("Metoclopramide", "Reglan"),
        ("Loperamide", "Imodium"),
        ("Bismuth Subsalicylate", "Pepto-Bismol"),
        ("Mesalamine", "Asacol"),
        ("Lactulose", "Enulose"),
        ("Polyethylene Glycol", "MiraLAX"),
        ("Docusate", "Colace"),
        ("Sucralfate", "Carafate"),
        ("Dicyclomine", "Bentyl"),
        ("Hyoscyamine", "Levsin"),
        ("Ursodiol", "Actigall"),
        ("Misoprostol", "Cytotec"),
        ("Lubiprostone", "Amitiza"),
    ],
    "Hematology": [
        ("Enoxaparin", "Lovenox"),
        ("Heparin", "Hep-Lock"),
        ("Apixaban", "Eliquis"),
        ("Rivaroxaban", "Xarelto"),
        ("Dabigatran", "Pradaxa"),
        ("Epoetin Alfa", "Epogen"),
        ("Darbepoetin Alfa", "Aranesp"),
        ("Filgrastim", "Neupogen"),
        ("Pegfilgrastim", "Neulasta"),
        ("Iron Sucrose", "Venofer"),
        ("Ferric Carboxymaltose", "Injectafer"),
        ("Tranexamic Acid", "Lysteda"),
        ("Aminocaproic Acid", "Amicar"),
        ("Phytonadione", "Mephyton"),
        ("Protamine", "Protamine Sulfate"),
        ("Hydroxyurea", "Hydrea"),
        ("Anagrelide", "Agrylin"),
        ("Eltrombopag", "Promacta"),
        ("Romiplostim", "Nplate"),
        ("Deferasirox", "Exjade"),
    ],
}

# Seasons for demand-spike modeling (month numbers)
FLU_SEASON_MONTHS = [11, 12, 1, 2, 3]  # Nov–Mar
ALLERGY_SEASON_MONTHS = [3, 4, 5, 6]  # Mar–Jun


def _generate_ndc() -> str:
    """Generate a realistic-looking NDC code (5-4-2 format)."""
    return f"{random.randint(10000,99999)}-{random.randint(1000,9999)}-{random.randint(10,99)}"


def _pick_strengths(dosage_form: str) -> str:
    """Return a plausible strength string based on dosage form."""
    if dosage_form in ("Tablet", "Capsule"):
        return random.choice(
            ["5mg", "10mg", "20mg", "25mg", "50mg", "100mg", "250mg", "500mg"]
        )
    if dosage_form in ("Injectable", "Powder for Injection"):
        return random.choice(
            ["1mg/mL", "2mg/mL", "5mg/mL", "10mg/mL", "50mg/vial", "100mg/vial"]
        )
    if dosage_form == "Oral Solution":
        return random.choice(["5mg/5mL", "10mg/5mL", "25mg/5mL", "100mg/5mL"])
    if dosage_form == "Topical Cream":
        return random.choice(["0.05%", "0.1%", "1%", "2%", "5%"])
    if dosage_form == "Inhalation Aerosol":
        return random.choice(["90mcg/act", "200mcg/act", "50mcg/act"])
    return random.choice(["10mg", "25mg", "50mg"])


# ---------------------------------------------------------------------------
# Drug generation
# ---------------------------------------------------------------------------

def generate_drugs(rng: np.random.Generator) -> pd.DataFrame:
    """Generate ~200 drug records across 10 therapeutic classes."""
    records: List[Dict] = []
    drug_id = 1

    for tc in THERAPEUTIC_CLASSES:
        names = DRUG_NAMES[tc]
        for generic, brand in names:
            num_mfrs = int(rng.choice([1, 1, 2, 2, 3, 3, 4, 5, 6]))
            single_source = 1 if num_mfrs == 1 else 0
            dosage_form = rng.choice(DOSAGE_FORMS)
            route = rng.choice(ROUTES)

            # Decide shortage status (15-20 % shortage, ~10 % resolved)
            status_roll = rng.random()
            if status_roll < 0.18:
                shortage_status = "Currently in Shortage"
                shortage_reason = rng.choice(SHORTAGE_REASONS)
                days_ago = int(rng.integers(10, 300))
                date_first_reported = (
                    datetime.now() - timedelta(days=days_ago)
                ).strftime("%Y-%m-%d")
            elif status_roll < 0.28:
                shortage_status = "Resolved"
                shortage_reason = rng.choice(SHORTAGE_REASONS)
                days_ago = int(rng.integers(60, 365))
                date_first_reported = (
                    datetime.now() - timedelta(days=days_ago)
                ).strftime("%Y-%m-%d")
            else:
                shortage_status = "No Shortage"
                shortage_reason = None
                date_first_reported = None

            records.append(
                {
                    "drug_id": drug_id,
                    "ndc_code": _generate_ndc(),
                    "generic_name": generic,
                    "brand_name": brand,
                    "therapeutic_class": tc,
                    "dosage_form": dosage_form,
                    "strength": _pick_strengths(dosage_form),
                    "route": route,
                    "manufacturer": rng.choice(MANUFACTURERS),
                    "num_manufacturers": num_mfrs,
                    "single_source": single_source,
                    "shortage_status": shortage_status,
                    "shortage_reason": shortage_reason,
                    "date_first_reported": date_first_reported,
                    "api_source_country": rng.choice(API_SOURCE_COUNTRIES),
                }
            )
            drug_id += 1

    return pd.DataFrame(records)


# ---------------------------------------------------------------------------
# Supply-chain generation
# ---------------------------------------------------------------------------

def generate_supply_chain(
    drugs_df: pd.DataFrame,
    rng: np.random.Generator,
    months: int = 12,
) -> pd.DataFrame:
    """Generate ~10,000 supply chain records over the last *months* months."""
    today = datetime.now().date()
    start_date = today - timedelta(days=months * 30)
    n_days = (today - start_date).days

    target_records = 10_000
    # Roughly records_per_drug = target / n_drugs — then sample dates
    n_drugs = len(drugs_df)
    records_per_drug = max(target_records // n_drugs, 10)

    rows: List[Dict] = []
    suppliers = MANUFACTURERS  # reuse as supplier names

    for _, drug in drugs_df.iterrows():
        drug_id = int(drug["drug_id"])
        is_shortage = drug["shortage_status"] == "Currently in Shortage"
        is_single = drug["single_source"] == 1
        base_lead_time = float(rng.uniform(14, 90))

        # Pick random dates for this drug
        n_records = int(rng.integers(
            max(records_per_drug - 15, 5),
            records_per_drug + 15,
        ))
        day_offsets = sorted(rng.choice(n_days, size=min(n_records, n_days), replace=False))

        for offset in day_offsets:
            record_date = start_date + timedelta(days=int(offset))
            progress = int(offset) / n_days  # 0 → 1 over the year

            # Lead time — increases toward end if in shortage
            lead_time = base_lead_time
            if is_shortage:
                lead_time *= 1.0 + 0.8 * progress + rng.normal(0, 0.05)
            else:
                lead_time *= 1.0 + rng.normal(0, 0.08)
            lead_time = max(lead_time, 3.0)

            # Manufacturing capacity — drops if in shortage
            base_cap = rng.uniform(75, 98)
            if is_shortage:
                cap = base_cap - 25 * progress + rng.normal(0, 3)
            else:
                cap = base_cap + rng.normal(0, 4)
            cap = float(np.clip(cap, 20, 100))

            # Raw material availability
            raw_mat = rng.uniform(60, 100)
            if is_shortage:
                raw_mat -= 30 * progress
            raw_mat = float(np.clip(raw_mat + rng.normal(0, 3), 10, 100))

            # Geopolitical risk
            geo_risk = float(rng.uniform(0.05, 0.35))
            if drug["api_source_country"] in ("China", "India"):
                geo_risk += 0.15
            if is_shortage:
                geo_risk += 0.2 * progress
            geo_risk = float(np.clip(geo_risk + rng.normal(0, 0.03), 0, 1))

            # Quality compliance
            quality = rng.uniform(80, 100)
            if is_shortage:
                quality -= 15 * progress
            quality = float(np.clip(quality + rng.normal(0, 2), 40, 100))

            # Batch yield
            batch_yield = rng.uniform(85, 99)
            if is_shortage:
                batch_yield -= 10 * progress
            batch_yield = float(np.clip(batch_yield + rng.normal(0, 2), 50, 100))

            # Shipping delay
            ship_delay = float(rng.uniform(0, 5))
            if is_shortage:
                ship_delay += 8 * progress
            ship_delay = max(ship_delay + rng.normal(0, 1), 0)

            rows.append(
                {
                    "drug_id": drug_id,
                    "date": record_date.isoformat(),
                    "supplier": rng.choice(suppliers),
                    "lead_time_days": round(lead_time, 1),
                    "lead_time_baseline": round(base_lead_time, 1),
                    "raw_material_availability": round(raw_mat, 1),
                    "manufacturing_capacity_pct": round(cap, 1),
                    "shipping_delay_days": round(float(ship_delay), 1),
                    "geopolitical_risk_score": round(geo_risk, 3),
                    "quality_compliance_score": round(quality, 1),
                    "batch_yield_rate": round(batch_yield, 1),
                }
            )

    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Inventory generation
# ---------------------------------------------------------------------------

def generate_inventory(
    drugs_df: pd.DataFrame,
    rng: np.random.Generator,
    months: int = 12,
) -> pd.DataFrame:
    """Generate ~50,000 daily inventory records over the last *months* months."""
    today = datetime.now().date()
    start_date = today - timedelta(days=months * 30)
    all_dates = pd.date_range(start_date, today, freq="D")

    target = 50_000
    n_drugs = len(drugs_df)
    records_per_drug = max(target // n_drugs, 30)
    # We'll sample a subset of days per drug to hit ~50k total
    sample_days = min(records_per_drug, len(all_dates))

    rows: List[Dict] = []

    for _, drug in drugs_df.iterrows():
        drug_id = int(drug["drug_id"])
        tc = drug["therapeutic_class"]
        is_shortage = drug["shortage_status"] == "Currently in Shortage"

        # Base demand depends on therapeutic class
        base_demand = int(rng.integers(50, 500))
        base_stock = int(base_demand * rng.uniform(15, 45))

        # Sample dates
        date_indices = sorted(
            rng.choice(len(all_dates), size=min(sample_days, len(all_dates)), replace=False)
        )

        stock = base_stock
        for idx in date_indices:
            current_date = all_dates[idx].date()
            month = current_date.month
            progress = idx / len(all_dates)

            # Seasonal demand adjustment
            seasonal_factor = 1.0
            if tc in ("Antibiotics", "Respiratory"):
                if month in FLU_SEASON_MONTHS:
                    seasonal_factor = rng.uniform(1.3, 1.8)
            if tc == "Respiratory" and month in ALLERGY_SEASON_MONTHS:
                seasonal_factor = max(seasonal_factor, rng.uniform(1.2, 1.5))

            demand = int(base_demand * seasonal_factor * (1 + rng.normal(0, 0.15)))
            demand = max(demand, 5)

            # Forecast is demand ± noise
            forecast = int(demand * rng.uniform(0.85, 1.15))
            forecast = max(forecast, 5)

            # Stock dynamics
            if is_shortage:
                # Stock gradually depletes
                stock = int(base_stock * max(1.0 - 0.9 * progress, 0.05))
                stock += int(rng.normal(0, base_stock * 0.03))
                stock = max(stock, 0)
            else:
                # Normal replenishment cycle
                stock = stock - demand + int(base_demand * rng.uniform(0.85, 1.15))
                stock = max(stock, int(base_stock * 0.1))

            reorder_point = int(base_demand * 7)
            safety_stock = int(base_demand * 5)
            days_of_supply = round(stock / max(demand, 1), 1)

            rows.append(
                {
                    "drug_id": drug_id,
                    "date": current_date.isoformat(),
                    "stock_level": max(stock, 0),
                    "demand_actual": demand,
                    "demand_forecast": forecast,
                    "reorder_point": reorder_point,
                    "days_of_supply": days_of_supply,
                    "safety_stock_level": safety_stock,
                }
            )

    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Database creation
# ---------------------------------------------------------------------------

DDL = """
CREATE TABLE IF NOT EXISTS drugs (
    drug_id          INTEGER PRIMARY KEY,
    ndc_code         TEXT,
    generic_name     TEXT,
    brand_name       TEXT,
    therapeutic_class TEXT,
    dosage_form      TEXT,
    strength         TEXT,
    route            TEXT,
    manufacturer     TEXT,
    num_manufacturers INTEGER,
    single_source    INTEGER,
    shortage_status  TEXT,
    shortage_reason  TEXT,
    date_first_reported TEXT,
    api_source_country TEXT
);

CREATE TABLE IF NOT EXISTS supply_chain (
    record_id                  INTEGER PRIMARY KEY AUTOINCREMENT,
    drug_id                    INTEGER REFERENCES drugs(drug_id),
    date                       TEXT,
    supplier                   TEXT,
    lead_time_days             REAL,
    lead_time_baseline         REAL,
    raw_material_availability  REAL,
    manufacturing_capacity_pct REAL,
    shipping_delay_days        REAL,
    geopolitical_risk_score    REAL,
    quality_compliance_score   REAL,
    batch_yield_rate           REAL
);

CREATE TABLE IF NOT EXISTS inventory (
    record_id         INTEGER PRIMARY KEY AUTOINCREMENT,
    drug_id           INTEGER REFERENCES drugs(drug_id),
    date              TEXT,
    stock_level       INTEGER,
    demand_actual     INTEGER,
    demand_forecast   INTEGER,
    reorder_point     INTEGER,
    days_of_supply    REAL,
    safety_stock_level INTEGER
);

CREATE TABLE IF NOT EXISTS predictions (
    prediction_id      INTEGER PRIMARY KEY AUTOINCREMENT,
    drug_id            INTEGER,
    prediction_date    TEXT,
    shortage_probability REAL,
    risk_tier          TEXT,
    days_until_shortage INTEGER,
    confidence_score   REAL,
    top_risk_factors   TEXT,
    forecast_30d       TEXT,
    created_at         TEXT
);
"""


def create_database(
    drugs_df: pd.DataFrame,
    supply_df: pd.DataFrame,
    inventory_df: pd.DataFrame,
    db_path: str = DB_PATH,
) -> None:
    """Write all dataframes to the SQLite database."""
    os.makedirs(os.path.dirname(db_path), exist_ok=True)

    # Remove existing DB to start fresh
    if os.path.exists(db_path):
        os.remove(db_path)

    conn = sqlite3.connect(db_path)
    try:
        conn.executescript(DDL)

        drugs_df.to_sql("drugs", conn, if_exists="append", index=False)
        supply_df.to_sql("supply_chain", conn, if_exists="append", index=False)
        inventory_df.to_sql("inventory", conn, if_exists="append", index=False)

        # Create indices for common queries
        conn.executescript("""
            CREATE INDEX IF NOT EXISTS idx_supply_drug_date
                ON supply_chain(drug_id, date);
            CREATE INDEX IF NOT EXISTS idx_inventory_drug_date
                ON inventory(drug_id, date);
            CREATE INDEX IF NOT EXISTS idx_predictions_drug
                ON predictions(drug_id);
            CREATE INDEX IF NOT EXISTS idx_drugs_status
                ON drugs(shortage_status);
        """)
        conn.commit()
    finally:
        conn.close()


# ---------------------------------------------------------------------------
# Summary statistics
# ---------------------------------------------------------------------------

def print_summary(
    drugs_df: pd.DataFrame,
    supply_df: pd.DataFrame,
    inventory_df: pd.DataFrame,
) -> None:
    """Print summary statistics for the generated data."""
    print("\n" + "=" * 65)
    print("  DRUG SHORTAGE PREDICTION SYSTEM - DATA GENERATION SUMMARY")
    print("=" * 65)

    print(f"\n[Drugs] Drugs generated:           {len(drugs_df):>6}")
    print(f"[Supply] Supply chain records:      {len(supply_df):>6}")
    print(f"[Inventory] Inventory records:         {len(inventory_df):>6}")

    print("\n-- Shortage Status Distribution --")
    for status, count in drugs_df["shortage_status"].value_counts().items():
        pct = count / len(drugs_df) * 100
        print(f"   {status:<25s} {count:>4}  ({pct:.1f}%)")

    print("\n-- Therapeutic Class Distribution --")
    for tc, count in drugs_df["therapeutic_class"].value_counts().items():
        print(f"   {tc:<25s} {count:>4}")

    print("\n-- Single-Source Drugs --")
    ss = drugs_df["single_source"].sum()
    print(f"   Single-source drugs:       {ss:>4}  ({ss / len(drugs_df) * 100:.1f}%)")

    print("\n-- Supply Chain Stats (last 12 months) --")
    print(f"   Avg lead time (days):      {supply_df['lead_time_days'].mean():>8.1f}")
    print(f"   Avg mfg capacity (%):      {supply_df['manufacturing_capacity_pct'].mean():>8.1f}")
    print(f"   Avg raw material avail:    {supply_df['raw_material_availability'].mean():>8.1f}")
    print(f"   Avg geopolitical risk:     {supply_df['geopolitical_risk_score'].mean():>8.3f}")

    print("\n-- Inventory Stats --")
    print(f"   Avg stock level:           {inventory_df['stock_level'].mean():>8.0f}")
    print(f"   Avg daily demand:          {inventory_df['demand_actual'].mean():>8.0f}")
    print(f"   Avg days of supply:        {inventory_df['days_of_supply'].mean():>8.1f}")

    print(f"\n[OK] Database saved to: {DB_PATH}")
    print("=" * 65 + "\n")


# ---------------------------------------------------------------------------
# Main entry-point
# ---------------------------------------------------------------------------

def main() -> None:
    """Generate all synthetic data and store in SQLite."""
    print("Starting synthetic data generation...")
    rng = np.random.default_rng(seed=42)

    print("   [1/4] Generating drugs...")
    drugs_df = generate_drugs(rng)

    print("   [2/4] Generating supply chain records...")
    supply_df = generate_supply_chain(drugs_df, rng, months=12)

    print("   [3/4] Generating inventory records...")
    inventory_df = generate_inventory(drugs_df, rng, months=12)

    print("   [4/4] Writing to SQLite database...")
    create_database(drugs_df, supply_df, inventory_df)

    print_summary(drugs_df, supply_df, inventory_df)


if __name__ == "__main__":
    main()
