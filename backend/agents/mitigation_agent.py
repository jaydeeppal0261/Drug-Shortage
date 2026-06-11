"""
Mitigation Agent for Drug Shortage Prediction System.

Generates context-aware, actionable mitigation strategies including
sourcing alternatives, inventory adjustments, clinical substitutions,
and communication plans — all tailored to the drug's risk tier.
"""

from __future__ import annotations

from typing import Any


class MitigationAgent:
    """Generates context-aware mitigation strategies for drug shortages.

    Strategies are tailored to risk tier (Critical / High / Medium / Low)
    and grounded in the specific risk factors identified by the prediction
    pipeline.
    """

    # ------------------------------------------------------------------
    # Therapeutic-alternative knowledge base
    # ------------------------------------------------------------------
    _THERAPEUTIC_ALTERNATIVES: dict[str, list[dict[str, str]]] = {
        # ---- Anti-infectives ----
        "amoxicillin": [
            {"drug_name": "Augmentin (Amoxicillin/Clavulanate)", "therapeutic_equivalence": "AB-rated",
             "availability_status": "Available", "notes": "Broader spectrum; covers beta-lactamase producers."},
            {"drug_name": "Cephalexin", "therapeutic_equivalence": "Therapeutic alternative",
             "availability_status": "Available", "notes": "First-generation cephalosporin; similar coverage."},
            {"drug_name": "Azithromycin", "therapeutic_equivalence": "Therapeutic alternative",
             "availability_status": "Available", "notes": "Macrolide; useful for penicillin-allergic patients."},
            {"drug_name": "Doxycycline", "therapeutic_equivalence": "Therapeutic alternative",
             "availability_status": "Available", "notes": "Tetracycline; broad-spectrum option."},
        ],
        "azithromycin": [
            {"drug_name": "Clarithromycin", "therapeutic_equivalence": "AB-rated",
             "availability_status": "Available", "notes": "Same macrolide class; similar spectrum."},
            {"drug_name": "Erythromycin", "therapeutic_equivalence": "Therapeutic alternative",
             "availability_status": "Available", "notes": "Older macrolide; GI side effects more common."},
            {"drug_name": "Doxycycline", "therapeutic_equivalence": "Therapeutic alternative",
             "availability_status": "Available", "notes": "Alternative for respiratory infections."},
        ],
        "ciprofloxacin": [
            {"drug_name": "Levofloxacin", "therapeutic_equivalence": "Therapeutic alternative",
             "availability_status": "Available", "notes": "Broader gram-positive coverage."},
            {"drug_name": "Moxifloxacin", "therapeutic_equivalence": "Therapeutic alternative",
             "availability_status": "Available", "notes": "Better anaerobic activity."},
            {"drug_name": "Trimethoprim/Sulfamethoxazole", "therapeutic_equivalence": "Therapeutic alternative",
             "availability_status": "Available", "notes": "For UTIs; narrower spectrum."},
        ],
        # ---- Cardiovascular ----
        "lisinopril": [
            {"drug_name": "Enalapril", "therapeutic_equivalence": "AB-rated",
             "availability_status": "Available", "notes": "Same ACE inhibitor class."},
            {"drug_name": "Ramipril", "therapeutic_equivalence": "AB-rated",
             "availability_status": "Available", "notes": "ACE inhibitor with cardiac-protective evidence."},
            {"drug_name": "Losartan", "therapeutic_equivalence": "Therapeutic alternative",
             "availability_status": "Available", "notes": "ARB; preferred if ACE-intolerant."},
        ],
        "amlodipine": [
            {"drug_name": "Nifedipine ER", "therapeutic_equivalence": "Therapeutic alternative",
             "availability_status": "Available", "notes": "Dihydropyridine CCB; extended-release formulation."},
            {"drug_name": "Felodipine", "therapeutic_equivalence": "Therapeutic alternative",
             "availability_status": "Available", "notes": "Same CCB class."},
        ],
        "metoprolol": [
            {"drug_name": "Atenolol", "therapeutic_equivalence": "Therapeutic alternative",
             "availability_status": "Available", "notes": "Cardioselective beta-blocker."},
            {"drug_name": "Carvedilol", "therapeutic_equivalence": "Therapeutic alternative",
             "availability_status": "Available", "notes": "Alpha/beta-blocker; preferred in heart failure."},
            {"drug_name": "Bisoprolol", "therapeutic_equivalence": "Therapeutic alternative",
             "availability_status": "Available", "notes": "Highly selective beta-1 blocker."},
        ],
        "atorvastatin": [
            {"drug_name": "Rosuvastatin", "therapeutic_equivalence": "Therapeutic alternative",
             "availability_status": "Available", "notes": "Higher potency statin."},
            {"drug_name": "Simvastatin", "therapeutic_equivalence": "Therapeutic alternative",
             "availability_status": "Available", "notes": "Moderate-intensity statin."},
            {"drug_name": "Pravastatin", "therapeutic_equivalence": "Therapeutic alternative",
             "availability_status": "Available", "notes": "Fewer drug interactions."},
        ],
        # ---- Pain / Anti-inflammatory ----
        "ibuprofen": [
            {"drug_name": "Naproxen", "therapeutic_equivalence": "Therapeutic alternative",
             "availability_status": "Available", "notes": "Longer half-life; twice-daily dosing."},
            {"drug_name": "Diclofenac", "therapeutic_equivalence": "Therapeutic alternative",
             "availability_status": "Available", "notes": "Potent NSAID; topical formulation available."},
            {"drug_name": "Acetaminophen", "therapeutic_equivalence": "Therapeutic alternative",
             "availability_status": "Available", "notes": "Analgesic only; no anti-inflammatory effect."},
        ],
        # ---- Diabetes ----
        "metformin": [
            {"drug_name": "Metformin ER", "therapeutic_equivalence": "AB-rated",
             "availability_status": "Available", "notes": "Extended-release formulation; better GI tolerance."},
            {"drug_name": "Glipizide", "therapeutic_equivalence": "Therapeutic alternative",
             "availability_status": "Available", "notes": "Sulfonylurea; different mechanism."},
            {"drug_name": "Sitagliptin", "therapeutic_equivalence": "Therapeutic alternative",
             "availability_status": "Available", "notes": "DPP-4 inhibitor; weight-neutral."},
        ],
        # ---- Oncology ----
        "tamoxifen": [
            {"drug_name": "Anastrozole", "therapeutic_equivalence": "Therapeutic alternative",
             "availability_status": "Available", "notes": "Aromatase inhibitor; post-menopausal patients."},
            {"drug_name": "Letrozole", "therapeutic_equivalence": "Therapeutic alternative",
             "availability_status": "Available", "notes": "Aromatase inhibitor alternative."},
        ],
        "cisplatin": [
            {"drug_name": "Carboplatin", "therapeutic_equivalence": "Therapeutic alternative",
             "availability_status": "Available", "notes": "Less nephrotoxic; dosing by AUC."},
            {"drug_name": "Oxaliplatin", "therapeutic_equivalence": "Therapeutic alternative",
             "availability_status": "Available", "notes": "Third-generation platinum; different toxicity profile."},
        ],
        # ---- Respiratory ----
        "albuterol": [
            {"drug_name": "Levalbuterol", "therapeutic_equivalence": "Therapeutic alternative",
             "availability_status": "Available", "notes": "R-isomer; potentially fewer side effects."},
            {"drug_name": "Ipratropium/Albuterol", "therapeutic_equivalence": "Therapeutic alternative",
             "availability_status": "Available", "notes": "Combination bronchodilator."},
        ],
        # ---- GI ----
        "omeprazole": [
            {"drug_name": "Esomeprazole", "therapeutic_equivalence": "Therapeutic alternative",
             "availability_status": "Available", "notes": "S-isomer of omeprazole."},
            {"drug_name": "Lansoprazole", "therapeutic_equivalence": "Therapeutic alternative",
             "availability_status": "Available", "notes": "Same PPI class."},
            {"drug_name": "Pantoprazole", "therapeutic_equivalence": "Therapeutic alternative",
             "availability_status": "Available", "notes": "PPI with fewer drug interactions."},
        ],
        # ---- CNS ----
        "sertraline": [
            {"drug_name": "Escitalopram", "therapeutic_equivalence": "Therapeutic alternative",
             "availability_status": "Available", "notes": "SSRI; well-tolerated."},
            {"drug_name": "Fluoxetine", "therapeutic_equivalence": "Therapeutic alternative",
             "availability_status": "Available", "notes": "SSRI; longest half-life in class."},
            {"drug_name": "Citalopram", "therapeutic_equivalence": "Therapeutic alternative",
             "availability_status": "Available", "notes": "SSRI; dose-dependent QT prolongation risk."},
        ],
    }

    # Therapeutic-class level fallback alternatives
    _CLASS_ALTERNATIVES: dict[str, list[dict[str, str]]] = {
        "Anti-infective": [
            {"drug_name": "Amoxicillin/Clavulanate", "therapeutic_equivalence": "Class alternative",
             "availability_status": "Check availability", "notes": "Broad-spectrum penicillin combination."},
            {"drug_name": "Cephalexin", "therapeutic_equivalence": "Class alternative",
             "availability_status": "Check availability", "notes": "First-generation cephalosporin."},
        ],
        "Cardiovascular": [
            {"drug_name": "Consult formulary", "therapeutic_equivalence": "Class alternative",
             "availability_status": "Varies", "notes": "Multiple alternatives exist within cardiovascular classes."},
        ],
        "Analgesic": [
            {"drug_name": "Acetaminophen", "therapeutic_equivalence": "Class alternative",
             "availability_status": "Available", "notes": "First-line analgesic."},
        ],
        "Oncology": [
            {"drug_name": "Consult oncology pharmacy", "therapeutic_equivalence": "Specialist review required",
             "availability_status": "Varies", "notes": "Oncology substitutions require protocol-level review."},
        ],
    }

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def generate_recommendations(
        self,
        prediction: dict[str, Any],
        drug_info: dict[str, Any],
        explanation: dict[str, Any],
    ) -> dict[str, Any]:
        """Generate a complete mitigation-strategy bundle.

        Parameters
        ----------
        prediction : dict
            Output from :class:`EnsemblePredictor.predict_drug`.
        drug_info : dict
            Row from the ``drugs`` table.
        explanation : dict
            Output from :class:`ExplanationEngine.generate_explanation`.

        Returns
        -------
        dict
            Keys: ``urgency_level``, ``recommendations``,
            ``alternative_drugs``, ``risk_mitigation_summary``.
        """
        risk_tier = prediction.get("risk_tier", "Low")
        urgency = self._urgency_from_tier(risk_tier)

        recommendations = self._build_recommendations(prediction, drug_info, explanation, risk_tier)
        alternatives = self._find_alternatives(drug_info, prediction)
        summary = self._build_summary(prediction, drug_info, recommendations, alternatives, urgency)

        return {
            "urgency_level": urgency,
            "recommendations": recommendations,
            "alternative_drugs": alternatives,
            "risk_mitigation_summary": summary,
        }

    # ------------------------------------------------------------------
    # Urgency mapping
    # ------------------------------------------------------------------

    @staticmethod
    def _urgency_from_tier(tier: str) -> str:
        return {"Critical": "Immediate", "High": "Short-term", "Medium": "Monitor", "Low": "Monitor"}.get(
            tier, "Monitor"
        )

    # ------------------------------------------------------------------
    # Recommendations builder
    # ------------------------------------------------------------------

    def _build_recommendations(
        self,
        prediction: dict,
        drug_info: dict,
        explanation: dict,
        risk_tier: str,
    ) -> list[dict[str, Any]]:
        recs: list[dict[str, Any]] = []
        risk_factors = prediction.get("top_risk_factors", [])
        factor_keys = {rf.get("factor", "") for rf in risk_factors}

        drug_name = drug_info.get("generic_name", prediction.get("drug_name", "the drug"))
        manufacturer = drug_info.get("manufacturer", prediction.get("manufacturer", "the manufacturer"))
        prob_pct = f"{prediction.get('shortage_probability', 0) * 100:.0f}%"

        # ============================================================
        # CRITICAL / HIGH tier recommendations
        # ============================================================
        if risk_tier in ("Critical", "High"):
            # 1. Emergency / alternative sourcing
            recs.append({
                "category": "Sourcing",
                "title": "Activate Alternative Sourcing Channels",
                "description": (
                    f"With a {prob_pct} shortage probability, initiate contact with secondary and "
                    f"tertiary suppliers. Evaluate FDA-approved importation pathways if domestic sources "
                    f"are exhausted."
                ),
                "priority": 1,
                "estimated_impact": "High — can secure 2–4 weeks of additional supply",
                "timeline": "24–72 hours",
                "action_items": [
                    "Contact GPO (Group Purchasing Organization) for emergency allocation",
                    "Reach out to at least 3 alternative wholesalers",
                    "Evaluate 503B compounding pharmacies if applicable",
                    f"Request expedited shipment from {manufacturer}",
                ],
            })

            # 2. Safety stock increase
            recs.append({
                "category": "Inventory",
                "title": "Increase Safety Stock Levels",
                "description": (
                    f"Raise safety stock for {drug_name} by 50–100% for the next 30 days to buffer "
                    f"against supply disruptions."
                ),
                "priority": 2,
                "estimated_impact": "Medium — extends runway by 7–14 days",
                "timeline": "Immediate",
                "action_items": [
                    "Update reorder point in inventory management system",
                    "Place expedited purchase order for maximum allowable quantity",
                    "Coordinate with warehouse for storage allocation",
                ],
            })

            # 3. Clinical conservation
            recs.append({
                "category": "Clinical",
                "title": "Implement Conservation Protocols",
                "description": (
                    "Activate drug-conservation protocols to extend current inventory. Review prescribing "
                    "guidelines for dose optimization and therapeutic duration."
                ),
                "priority": 2,
                "estimated_impact": "Medium — can reduce consumption 10–25%",
                "timeline": "1–3 days",
                "action_items": [
                    "Notify P&T committee of impending shortage",
                    "Review therapeutic guidelines for minimum effective doses",
                    "Implement automatic therapeutic substitution where approved",
                    "Restrict dispensing to verified clinical need",
                ],
            })

            # 4. Communication
            recs.append({
                "category": "Communication",
                "title": "Stakeholder Notification & Escalation",
                "description": (
                    "Notify all relevant stakeholders including clinical staff, pharmacy leadership, "
                    "and regulatory bodies as required."
                ),
                "priority": 1 if risk_tier == "Critical" else 3,
                "estimated_impact": "High — enables coordinated response across the organization",
                "timeline": "Immediate",
                "action_items": [
                    "Send shortage alert to pharmacy directors and clinical leads",
                    "Update internal drug-shortage dashboard",
                    "Notify FDA Drug Shortage Staff if applicable (21 CFR 314.81)",
                    "Prepare patient communication materials",
                ],
            })

        # ============================================================
        # CRITICAL-only extras
        # ============================================================
        if risk_tier == "Critical":
            recs.append({
                "category": "Clinical",
                "title": "Therapeutic Substitution Protocol",
                "description": (
                    f"Prepare and disseminate a therapeutic-substitution protocol for {drug_name}. "
                    f"Obtain P&T approval for automatic interchange with designated alternatives."
                ),
                "priority": 1,
                "estimated_impact": "Critical — ensures patient care continuity",
                "timeline": "24–48 hours",
                "action_items": [
                    "Draft substitution protocol with clinical pharmacist",
                    "Obtain emergency P&T committee approval",
                    "Update EHR order sets with approved alternatives",
                    "Educate nursing and medical staff on substitution rationale",
                ],
            })

            recs.append({
                "category": "Sourcing",
                "title": "Regulatory & Emergency Import Pathways",
                "description": (
                    "Explore FDA temporary importation policies and engage with the Drug Shortage "
                    "staff for potential allocation assistance."
                ),
                "priority": 2,
                "estimated_impact": "High — may unlock additional supply channels",
                "timeline": "1–2 weeks",
                "action_items": [
                    "File FDA MedWatch report if not already reported",
                    "Contact FDA Drug Shortage Staff for allocation guidance",
                    "Evaluate temporary importation under section 801(d)(1)(B)",
                    "Engage with ASHP Drug Shortage Resource Center",
                ],
            })

        # ============================================================
        # MEDIUM tier
        # ============================================================
        if risk_tier == "Medium":
            recs.append({
                "category": "Inventory",
                "title": "Pre-Order Additional Supply",
                "description": (
                    f"Place a pre-emptive order for {drug_name} to build a 2-week buffer above "
                    f"current safety stock levels."
                ),
                "priority": 3,
                "estimated_impact": "Medium — provides additional buffer",
                "timeline": "1–2 weeks",
                "action_items": [
                    "Calculate optimal pre-order quantity based on demand forecast",
                    "Coordinate with procurement for budget approval",
                    "Confirm supplier lead-time commitments",
                ],
            })

            recs.append({
                "category": "Sourcing",
                "title": "Diversify Supplier Base",
                "description": (
                    "Identify and qualify secondary suppliers to reduce single-source dependency risk."
                ),
                "priority": 3,
                "estimated_impact": "Medium — reduces long-term supply risk",
                "timeline": "2–4 weeks",
                "action_items": [
                    "Research alternative suppliers and distributors",
                    "Request pricing and lead-time quotes from 2–3 vendors",
                    "Begin supplier qualification process",
                ],
            })

            recs.append({
                "category": "Clinical",
                "title": "Review Demand Forecast Accuracy",
                "description": (
                    "Audit demand-forecasting models to ensure seasonal and trend adjustments are "
                    "properly calibrated."
                ),
                "priority": 4,
                "estimated_impact": "Low — improves future prediction accuracy",
                "timeline": "1–2 weeks",
                "action_items": [
                    "Compare forecasted vs. actual demand for the past 90 days",
                    "Adjust seasonal coefficients if deviation exceeds 15%",
                    "Validate reorder-point calculations",
                ],
            })

            recs.append({
                "category": "Communication",
                "title": "Internal Awareness Communication",
                "description": "Issue an informational bulletin to pharmacy staff about the elevated risk level.",
                "priority": 4,
                "estimated_impact": "Low — keeps team informed and vigilant",
                "timeline": "1 week",
                "action_items": [
                    "Draft and distribute internal memo",
                    "Add drug to watch-list in shortage tracking system",
                ],
            })

        # ============================================================
        # LOW tier
        # ============================================================
        if risk_tier == "Low":
            recs.append({
                "category": "Inventory",
                "title": "Routine Inventory Monitoring",
                "description": f"Continue standard monitoring for {drug_name}. No immediate action required.",
                "priority": 5,
                "estimated_impact": "Low — maintains awareness",
                "timeline": "Ongoing",
                "action_items": [
                    "Verify safety stock levels are within policy",
                    "Review inventory dashboard weekly",
                ],
            })

            recs.append({
                "category": "Sourcing",
                "title": "Supplier Relationship Management",
                "description": (
                    "Maintain regular communication with current suppliers; review contract terms at next renewal."
                ),
                "priority": 5,
                "estimated_impact": "Low — supports long-term supply stability",
                "timeline": "Next contract cycle",
                "action_items": [
                    "Schedule quarterly business review with primary supplier",
                    "Benchmark pricing against market",
                ],
            })

        # ---- Factor-specific add-ons ----
        if "lead_time_ratio" in factor_keys and risk_tier in ("Critical", "High"):
            recs.append({
                "category": "Sourcing",
                "title": "Expedite Current Orders",
                "description": (
                    "Lead-time inflation is a key driver. Negotiate expedited shipping or partial "
                    "shipments on open purchase orders."
                ),
                "priority": 2,
                "estimated_impact": "Medium — reduces effective lead time",
                "timeline": "24–48 hours",
                "action_items": [
                    "Contact supplier for expedited shipping options",
                    "Authorize premium freight if cost-justified",
                    "Request partial shipment of available quantities",
                ],
            })

        if "geopolitical_risk" in factor_keys:
            recs.append({
                "category": "Sourcing",
                "title": "Geopolitical Risk Contingency",
                "description": (
                    "Elevated geopolitical risk affects the API supply chain. Explore domestic or "
                    "allied-nation sourcing."
                ),
                "priority": 2 if risk_tier in ("Critical", "High") else 4,
                "estimated_impact": "Medium — mitigates geopolitical exposure",
                "timeline": "2–6 weeks",
                "action_items": [
                    "Identify alternative API sources in lower-risk regions",
                    "Assess strategic stockpile eligibility",
                    "Monitor geopolitical developments via supply-chain intelligence feeds",
                ],
            })

        if "quality_compliance" in factor_keys:
            recs.append({
                "category": "Clinical",
                "title": "Quality & Regulatory Monitoring",
                "description": (
                    "Quality-compliance issues at the manufacturing site may lead to regulatory action. "
                    "Monitor FDA warning letters and import alerts."
                ),
                "priority": 2 if risk_tier in ("Critical", "High") else 3,
                "estimated_impact": "Medium — early warning of supply disruption",
                "timeline": "Ongoing",
                "action_items": [
                    "Monitor FDA inspection database for facility updates",
                    "Review recent FDA Form 483 observations for the manufacturer",
                    "Prepare contingency if manufacturing halt is ordered",
                ],
            })

        # Sort by priority
        recs.sort(key=lambda r: r["priority"])

        # Cap at 8 recommendations
        return recs[:8]

    # ------------------------------------------------------------------
    # Alternatives lookup
    # ------------------------------------------------------------------

    def _find_alternatives(
        self, drug_info: dict, prediction: dict
    ) -> list[dict[str, str]]:
        drug_name = (
            drug_info.get("generic_name", "") or prediction.get("drug_name", "")
        ).lower().strip()
        therapeutic_class = (
            drug_info.get("therapeutic_class", "") or prediction.get("therapeutic_class", "")
        ).strip()

        # Exact-match lookup
        for key, alts in self._THERAPEUTIC_ALTERNATIVES.items():
            if key in drug_name:
                return alts

        # Class-level fallback
        for cls_key, alts in self._CLASS_ALTERNATIVES.items():
            if cls_key.lower() in therapeutic_class.lower():
                return alts

        # Generic fallback
        return [
            {
                "drug_name": "Consult therapeutic formulary",
                "therapeutic_equivalence": "Requires clinical review",
                "availability_status": "Varies",
                "notes": (
                    f"No pre-mapped alternatives for {drug_name}. Consult P&T committee "
                    f"for therapeutic class '{therapeutic_class}'."
                ),
            }
        ]

    # ------------------------------------------------------------------
    # Summary builder
    # ------------------------------------------------------------------

    @staticmethod
    def _build_summary(
        prediction: dict,
        drug_info: dict,
        recommendations: list[dict],
        alternatives: list[dict],
        urgency: str,
    ) -> str:
        drug_name = drug_info.get("generic_name", prediction.get("drug_name", "This drug"))
        prob_pct = f"{prediction.get('shortage_probability', 0) * 100:.0f}%"
        risk_tier = prediction.get("risk_tier", "Unknown")
        n_recs = len(recommendations)
        n_alts = len(alternatives)
        top_cats = list({r["category"] for r in recommendations[:4]})

        summary = (
            f"Risk mitigation plan for {drug_name} (risk tier: {risk_tier}, "
            f"shortage probability: {prob_pct}). "
            f"Urgency level: {urgency}. "
            f"{n_recs} recommendations have been generated across {', '.join(top_cats)} categories. "
        )

        if n_alts and alternatives[0]["drug_name"] != "Consult therapeutic formulary":
            alt_names = ", ".join(a["drug_name"] for a in alternatives[:3])
            summary += f"Therapeutic alternatives to consider include: {alt_names}. "

        if urgency == "Immediate":
            summary += (
                "Immediate action is required — begin executing Priority 1 recommendations within 24 hours."
            )
        elif urgency == "Short-term":
            summary += "Proactive steps should be initiated within the next 1–2 weeks."
        else:
            summary += "Continue routine monitoring and revisit at the next review cycle."

        return summary
