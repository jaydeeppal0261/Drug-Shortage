"""
Explanation Engine Agent for Drug Shortage Prediction System.

Generates natural-language explanations from prediction data using
rule-based templates that produce professional, data-driven prose.
"""

from __future__ import annotations

import math
from datetime import datetime
from typing import Any


class ExplanationEngine:
    """Generates natural-language explanations from prediction data.

    Uses rule-based templates to produce professional prose that references
    specific numbers and provides actionable context for healthcare
    supply-chain professionals.
    """

    # ---- impact-level thresholds (absolute factor impact) ----
    _IMPACT_THRESHOLDS = {
        "Critical": 0.30,
        "High": 0.20,
        "Medium": 0.10,
        "Low": 0.0,
    }

    # ---- human-readable names for risk-factor keys ----
    _FACTOR_DISPLAY = {
        "lead_time_ratio": "Supplier Lead-Time Increase",
        "demand_spike": "Demand Spike",
        "demand_volatility": "Demand Volatility",
        "manufacturing_capacity": "Manufacturing Capacity Decline",
        "raw_material_availability": "Raw-Material Availability",
        "quality_compliance": "Quality-Compliance Issue",
        "single_source_risk": "Single-Source Dependency",
        "geopolitical_risk": "Geopolitical Risk",
        "days_of_supply": "Low Days-of-Supply",
        "shipping_delay": "Shipping Delay",
        "seasonal_demand": "Seasonal Demand Pressure",
        "stock_trend": "Declining Stock Trend",
        "batch_yield_rate": "Batch Yield Decline",
    }

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def generate_explanation(
        self,
        prediction: dict[str, Any],
        drug_info: dict[str, Any],
        supply_chain: list[dict[str, Any]],
        inventory: list[dict[str, Any]],
    ) -> dict[str, Any]:
        """Generate a complete explanation bundle."""
        import os
        import json
        import urllib.request
        import urllib.parse

        detailed_factors = self._build_detailed_factors(prediction, drug_info, supply_chain, inventory)

        api_key = os.environ.get("GEMINI_API_KEY")
        if api_key:
            try:
                drug_name = drug_info.get("generic_name") or prediction.get("drug_name", "Unknown Drug")
                brand = drug_info.get("brand_name", "")
                ndc = drug_info.get("ndc_code") or prediction.get("ndc_code", "N/A")
                strength = drug_info.get("strength", "")
                label = f"{drug_name} {strength} ({brand})".strip()

                prompt = f"""
You are an expert AI clinical pharmacist and supply-chain risk analyst. Analyze this drug shortage risk data:
Drug: {label}
NDC: {ndc}
Manufacturer: {drug_info.get("manufacturer")}
Therapeutic Class: {drug_info.get("therapeutic_class")}
Shortage Probability: {prediction.get("shortage_probability", 0)*100:.1f}%
Risk Tier: {prediction.get("risk_tier")}
Days until shortage: {prediction.get("days_until_shortage")}
Confidence: {prediction.get("confidence_score", 0)*100:.1f}%

Recent supply chain metrics:
- Lead Time (Current): {prediction.get("lead_time_current")} days
- Lead Time (Baseline): {prediction.get("lead_time_baseline")} days
- Manufacturing Capacity: {prediction.get("manufacturing_capacity", 0)*100:.1f}%

Factors causing shortage: {detailed_factors}

Generate a concise, professional assessment containing:
1. "summary": A professional 1-paragraph summary (like the example output) explaining the shortage risk, the drivers, and the impact.
2. "trend_analysis": A paragraph about recent inventory, demand, and lead-time trends.
3. "historical_context": Context about past shortages or single-source dependency.
4. "risk_timeline": When the shortage might occur and the urgency of action.

Format your response strictly as a JSON object with these keys:
"summary": "...",
"trend_analysis": "...",
"historical_context": "...",
"risk_timeline": "..."
Do not output markdown code blocks (like ```json). Return ONLY the raw JSON string.
"""
                url = f"https://generativelanguage.googleapis.com/v1beta/models/gemini-1.5-flash:generateContent?key={api_key}"
                headers = {"Content-Type": "application/json"}
                body = {
                    "contents": [{"parts": [{"text": prompt}]}]
                }
                
                req = urllib.request.Request(url, data=json.dumps(body).encode("utf-8"), headers=headers, method="POST")
                with urllib.request.urlopen(req, timeout=8) as resp:
                    resp_data = json.loads(resp.read().decode("utf-8"))
                    text = resp_data["candidates"][0]["content"]["parts"][0]["text"].strip()
                    # Strip markdown block tags if LLM returned them anyway
                    if text.startswith("```"):
                        lines = text.split("\n")
                        if lines[0].startswith("```"):
                            lines = lines[1:]
                        if lines[-1].startswith("```"):
                            lines = lines[:-1]
                        text = "\n".join(lines).strip()
                    parsed = json.loads(text)
                    return {
                        "summary": parsed.get("summary", ""),
                        "detailed_factors": detailed_factors,
                        "trend_analysis": parsed.get("trend_analysis", ""),
                        "historical_context": parsed.get("historical_context", ""),
                        "risk_timeline": parsed.get("risk_timeline", "")
                    }
            except Exception as e:
                # Fall back to template-based engine
                pass

        summary = self._build_summary(prediction, drug_info, supply_chain, inventory, detailed_factors)
        trend_analysis = self._build_trend_analysis(prediction, supply_chain, inventory)
        historical_context = self._build_historical_context(prediction, drug_info)
        risk_timeline = self._build_risk_timeline(prediction, drug_info, inventory)

        return {
            "summary": summary,
            "detailed_factors": detailed_factors,
            "trend_analysis": trend_analysis,
            "historical_context": historical_context,
            "risk_timeline": risk_timeline,
        }

    # ------------------------------------------------------------------
    # Summary
    # ------------------------------------------------------------------

    def _build_summary(
        self,
        prediction: dict,
        drug_info: dict,
        supply_chain: list[dict],
        inventory: list[dict],
        detailed_factors: list[dict],
    ) -> str:
        drug_name = drug_info.get("generic_name") or prediction.get("drug_name", "Unknown Drug")
        brand = drug_info.get("brand_name", "")
        ndc = drug_info.get("ndc_code") or prediction.get("ndc_code", "N/A")
        strength = drug_info.get("strength", "")
        label = f"{drug_name}"
        if strength:
            label += f" {strength}"
        if brand:
            label += f" ({brand})"

        prob = prediction.get("shortage_probability", 0)
        prob_pct = f"{prob * 100:.0f}%"
        risk_tier = prediction.get("risk_tier", "Unknown")
        days_until = prediction.get("days_until_shortage", 0)

        # Primary driver sentence
        driver_parts: list[str] = []
        for df in detailed_factors[:3]:
            driver_parts.append(df["explanation"])
        drivers_text = ". ".join(driver_parts) if driver_parts else "Multiple compounding factors are contributing to elevated risk"

        # Days of supply
        dos = self._latest_days_of_supply(inventory)
        dos_text = f"With approximately {dos:.0f} days of supply remaining, " if dos else ""

        # Single source
        single_src = drug_info.get("single_source", 0)
        src_text = "and a single-source dependency, " if single_src else ""

        # Urgency
        if risk_tier == "Critical":
            urgency = "immediate action is recommended"
        elif risk_tier == "High":
            urgency = "proactive mitigation steps should be initiated"
        elif risk_tier == "Medium":
            urgency = "close monitoring and contingency planning are advised"
        else:
            urgency = "routine monitoring should continue"

        summary = (
            f"{label} (NDC: {ndc}) has a {prob_pct} probability of shortage within the next "
            f"{days_until} days (risk tier: {risk_tier}). "
            f"{drivers_text}. "
            f"{dos_text}{src_text}{urgency}."
        )
        return summary

    # ------------------------------------------------------------------
    # Detailed factors
    # ------------------------------------------------------------------

    def _build_detailed_factors(
        self,
        prediction: dict,
        drug_info: dict,
        supply_chain: list[dict],
        inventory: list[dict],
    ) -> list[dict]:
        factors: list[dict] = []
        top_risk = prediction.get("top_risk_factors", [])

        for rf in top_risk:
            factor_key = rf.get("factor", "")
            impact = rf.get("impact", 0.0)
            direction = rf.get("direction", "increasing")
            description = rf.get("description", "")

            impact_level = self._impact_level(abs(impact))
            display_name = self._FACTOR_DISPLAY.get(factor_key, factor_key.replace("_", " ").title())

            explanation, data_point = self._factor_explanation(
                factor_key, impact, direction, drug_info, supply_chain, inventory, prediction
            )

            factors.append(
                {
                    "factor": display_name,
                    "impact_level": impact_level,
                    "explanation": explanation,
                    "data_point": data_point,
                }
            )

        # Sort by severity
        severity_order = {"Critical": 0, "High": 1, "Medium": 2, "Low": 3}
        factors.sort(key=lambda f: severity_order.get(f["impact_level"], 4))
        return factors

    def _factor_explanation(
        self,
        factor_key: str,
        impact: float,
        direction: str,
        drug_info: dict,
        supply_chain: list[dict],
        inventory: list[dict],
        prediction: dict,
    ) -> tuple[str, str]:
        """Return (explanation_sentence, data_point_string) for a factor."""

        lt_current = prediction.get("lead_time_current", 0)
        lt_baseline = prediction.get("lead_time_baseline", 0)
        mfg_cap = prediction.get("manufacturing_capacity", 0)
        manufacturer = drug_info.get("manufacturer", prediction.get("manufacturer", "the manufacturer"))
        current_stock = prediction.get("current_stock", 0)
        avg_demand = prediction.get("avg_daily_demand", 0)

        if factor_key == "lead_time_ratio" and lt_baseline:
            pct = abs(lt_current - lt_baseline) / lt_baseline * 100
            expl = (
                f"supplier lead time increased by {pct:.0f}% from "
                f"{lt_baseline:.1f} to {lt_current:.1f} days"
            )
            dp = f"{lt_current:.1f} days (baseline {lt_baseline:.1f})"

        elif factor_key == "manufacturing_capacity":
            cap_pct = mfg_cap * 100 if mfg_cap <= 1 else mfg_cap
            expl = (
                f"manufacturing capacity at {manufacturer} has dropped to "
                f"{cap_pct:.0f}%, indicating production constraints"
            )
            dp = f"{cap_pct:.0f}% capacity"

        elif factor_key == "demand_spike":
            expl = f"a notable spike in demand has been detected, with average daily demand reaching {avg_demand:.1f} units"
            dp = f"{avg_demand:.1f} units/day"

        elif factor_key == "demand_volatility":
            expl = f"demand has become highly volatile, making inventory planning more difficult"
            dp = f"impact score {abs(impact):.2f}"

        elif factor_key == "days_of_supply":
            dos = self._latest_days_of_supply(inventory)
            expl = f"only {dos:.0f} days of supply remain based on current consumption rates"
            dp = f"{dos:.0f} days remaining"

        elif factor_key == "single_source_risk":
            expl = f"the drug is sourced from a single manufacturer ({manufacturer}), creating concentration risk"
            dp = "single-source"

        elif factor_key == "raw_material_availability":
            avail = self._latest_supply_field(supply_chain, "raw_material_availability")
            avail_pct = avail * 100 if avail and avail <= 1 else (avail or 0)
            expl = f"raw-material availability has declined to {avail_pct:.0f}%"
            dp = f"{avail_pct:.0f}% availability"

        elif factor_key == "geopolitical_risk":
            score = self._latest_supply_field(supply_chain, "geopolitical_risk_score")
            score_val = score if score else 0
            expl = f"geopolitical risk score is elevated at {score_val:.2f}, reflecting supply-route instability"
            dp = f"score {score_val:.2f}"

        elif factor_key == "quality_compliance":
            qc = self._latest_supply_field(supply_chain, "quality_compliance_score")
            qc_pct = qc * 100 if qc and qc <= 1 else (qc or 0)
            expl = f"quality-compliance score has fallen to {qc_pct:.0f}%, signalling potential regulatory action"
            dp = f"{qc_pct:.0f}% compliance"

        elif factor_key == "shipping_delay":
            delay = self._latest_supply_field(supply_chain, "shipping_delay_days")
            delay_val = delay if delay else 0
            expl = f"shipping delays averaging {delay_val:.1f} days are compounding lead-time pressure"
            dp = f"{delay_val:.1f} days delay"

        elif factor_key == "seasonal_demand":
            expl = f"seasonal demand patterns indicate a {abs(impact) * 100:.0f}% above-average consumption period"
            dp = f"{abs(impact) * 100:.0f}% seasonal increase"

        elif factor_key == "stock_trend":
            expl = f"stock levels show a sustained declining trend over the observation window"
            dp = f"impact score {abs(impact):.2f}"

        elif factor_key == "batch_yield_rate":
            byield = self._latest_supply_field(supply_chain, "batch_yield_rate")
            byield_pct = byield * 100 if byield and byield <= 1 else (byield or 0)
            expl = f"batch yield rate has dropped to {byield_pct:.0f}%, reducing effective output"
            dp = f"{byield_pct:.0f}% yield"

        else:
            expl = f"{factor_key.replace('_', ' ')} is contributing to elevated risk (impact {abs(impact):.2f})"
            dp = f"impact {abs(impact):.2f}"

        return expl, dp

    # ------------------------------------------------------------------
    # Trend analysis
    # ------------------------------------------------------------------

    def _build_trend_analysis(
        self, prediction: dict, supply_chain: list[dict], inventory: list[dict]
    ) -> str:
        parts: list[str] = []

        # Inventory trend
        if inventory:
            stocks = [r.get("stock_level", 0) for r in inventory if r.get("stock_level") is not None]
            if len(stocks) >= 2:
                first_half = stocks[: len(stocks) // 2]
                second_half = stocks[len(stocks) // 2 :]
                avg_first = sum(first_half) / len(first_half) if first_half else 0
                avg_second = sum(second_half) / len(second_half) if second_half else 0
                if avg_first > 0:
                    change_pct = (avg_second - avg_first) / avg_first * 100
                    direction = "decreased" if change_pct < 0 else "increased"
                    parts.append(
                        f"Stock levels have {direction} by {abs(change_pct):.1f}% over the observation period, "
                        f"moving from an average of {avg_first:,.0f} to {avg_second:,.0f} units."
                    )

        # Demand trend
        if inventory:
            demands = [r.get("demand_actual", 0) for r in inventory if r.get("demand_actual") is not None]
            if len(demands) >= 2:
                avg_demand_early = sum(demands[: len(demands) // 2]) / max(len(demands) // 2, 1)
                avg_demand_late = sum(demands[len(demands) // 2 :]) / max(len(demands) // 2, 1)
                if avg_demand_early > 0:
                    d_change = (avg_demand_late - avg_demand_early) / avg_demand_early * 100
                    d_dir = "risen" if d_change > 0 else "fallen"
                    parts.append(
                        f"Daily demand has {d_dir} by {abs(d_change):.1f}% in the recent window, "
                        f"averaging {avg_demand_late:,.0f} units per day."
                    )

        # Lead-time trend
        if supply_chain:
            lts = [r.get("lead_time_days", 0) for r in supply_chain if r.get("lead_time_days") is not None]
            if len(lts) >= 2:
                avg_lt_early = sum(lts[: len(lts) // 2]) / max(len(lts) // 2, 1)
                avg_lt_late = sum(lts[len(lts) // 2 :]) / max(len(lts) // 2, 1)
                if avg_lt_early > 0:
                    lt_change = (avg_lt_late - avg_lt_early) / avg_lt_early * 100
                    lt_dir = "increased" if lt_change > 0 else "decreased"
                    parts.append(
                        f"Supplier lead times have {lt_dir} by {abs(lt_change):.1f}%, "
                        f"from {avg_lt_early:.1f} to {avg_lt_late:.1f} days."
                    )

        # Forecast trend
        forecast = prediction.get("forecast_30d", [])
        if forecast and len(forecast) >= 2:
            start_stock = forecast[0].get("predicted_stock", 0)
            end_stock = forecast[-1].get("predicted_stock", 0)
            if start_stock > 0:
                f_change = (end_stock - start_stock) / start_stock * 100
                parts.append(
                    f"The 30-day forecast projects stock moving from {start_stock:,.0f} to "
                    f"{end_stock:,.0f} units ({f_change:+.1f}%)."
                )

        if not parts:
            return "Insufficient historical data is available to perform a detailed trend analysis at this time."

        return " ".join(parts)

    # ------------------------------------------------------------------
    # Historical context
    # ------------------------------------------------------------------

    def _build_historical_context(self, prediction: dict, drug_info: dict) -> str:
        shortage_status = drug_info.get("shortage_status", "")
        shortage_reason = drug_info.get("shortage_reason", "")
        date_first = drug_info.get("date_first_reported", "")
        single_source = drug_info.get("single_source", 0)
        num_mfg = drug_info.get("num_manufacturers", 0)
        api_country = drug_info.get("api_source_country", "")
        drug_name = drug_info.get("generic_name", prediction.get("drug_name", "This drug"))

        parts: list[str] = []

        if shortage_status and shortage_status.lower() not in ("none", "normal", ""):
            parts.append(
                f"{drug_name} is currently listed with a shortage status of '{shortage_status}'."
            )
            if shortage_reason:
                parts.append(f"The reported reason is: {shortage_reason}.")
            if date_first:
                parts.append(f"The shortage was first reported on {date_first}.")
        else:
            parts.append(f"{drug_name} does not have a currently active shortage on record.")

        if single_source:
            parts.append(
                "This is a single-source drug, meaning supply disruptions cannot be offset by alternative manufacturers."
            )
        elif num_mfg:
            parts.append(f"There are {num_mfg} known manufacturers, which provides some supply redundancy.")

        if api_country:
            parts.append(f"The active pharmaceutical ingredient (API) is sourced from {api_country}.")

        return " ".join(parts) if parts else "No significant historical context is available for this drug."

    # ------------------------------------------------------------------
    # Risk timeline
    # ------------------------------------------------------------------

    def _build_risk_timeline(
        self, prediction: dict, drug_info: dict, inventory: list[dict]
    ) -> str:
        days_until = prediction.get("days_until_shortage", 0)
        risk_tier = prediction.get("risk_tier", "Unknown")
        prob = prediction.get("shortage_probability", 0)
        dos = self._latest_days_of_supply(inventory)
        conf = prediction.get("confidence_score", 0)

        parts: list[str] = []

        if risk_tier == "Critical":
            parts.append(
                f"Based on current trajectories, a shortage event is projected within {days_until} days "
                f"(confidence {conf * 100:.0f}%). This is classified as a Critical-risk scenario."
            )
        elif risk_tier == "High":
            parts.append(
                f"A potential shortage window opens in approximately {days_until} days "
                f"(confidence {conf * 100:.0f}%). The situation is classified as High risk."
            )
        elif risk_tier == "Medium":
            parts.append(
                f"Under current conditions, a shortage could materialize in roughly {days_until} days. "
                f"The risk level is Medium, warranting proactive monitoring."
            )
        else:
            parts.append(
                f"No imminent shortage is anticipated. The estimated buffer is {days_until} days "
                f"under current demand patterns."
            )

        if dos:
            if dos < days_until:
                parts.append(
                    f"Current days-of-supply ({dos:.0f}) is below the projected shortage horizon, "
                    f"meaning replenishment must occur before the predicted event."
                )
            else:
                parts.append(
                    f"Current days-of-supply ({dos:.0f}) provides a buffer beyond the projected timeline."
                )

        # Forecast cross-below-zero check
        forecast = prediction.get("forecast_30d", [])
        critical_day = None
        for point in forecast:
            if point.get("predicted_stock", 1) <= 0:
                critical_day = point.get("day")
                break
        if critical_day:
            parts.append(
                f"The LSTM forecast predicts stock depletion as early as day {critical_day} of the 30-day window."
            )

        return " ".join(parts) if parts else "Unable to determine a precise risk timeline with available data."

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _impact_level(self, value: float) -> str:
        for level, threshold in self._IMPACT_THRESHOLDS.items():
            if value >= threshold:
                return level
        return "Low"

    @staticmethod
    def _latest_days_of_supply(inventory: list[dict]) -> float:
        if not inventory:
            return 0.0
        for record in reversed(inventory):
            val = record.get("days_of_supply")
            if val is not None:
                return float(val)
        return 0.0

    @staticmethod
    def _latest_supply_field(supply_chain: list[dict], field: str) -> float | None:
        if not supply_chain:
            return None
        for record in reversed(supply_chain):
            val = record.get(field)
            if val is not None:
                return float(val)
        return None
