"""
Chat Agent for Drug Shortage Prediction System.

Provides a conversational interface that understands natural-language
queries about drug shortages, risk factors, and mitigation strategies.
Uses keyword / pattern matching for intent classification and returns
Markdown-formatted responses.
"""

from __future__ import annotations

import re
from typing import Any

from backend.data.database import DrugShortageDB
from backend.agents.explanation_engine import ExplanationEngine
from backend.agents.mitigation_agent import MitigationAgent


class ChatAgent:
    """AI-style chat agent for the Drug Shortage Prediction System.

    Handles free-text user queries, classifies intent, retrieves relevant
    data, and returns rich Markdown responses with follow-up suggestions.
    """

    def __init__(self, db_path: str) -> None:
        self.db = DrugShortageDB(db_path)
        self.explanation_engine = ExplanationEngine()
        self.mitigation_agent = MitigationAgent()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def process_message(self, message: str) -> dict[str, Any]:
        """Process a user chat message and return a response.

        Parameters
        ----------
        message : str
            Free-text user message.

        Returns
        -------
        dict
            Keys: ``response`` (Markdown str), ``data`` (dict | None),
            ``suggestions`` (list[str]).
        """
        message_lower = message.lower().strip()

        # Try each intent handler in priority order
        for handler in (
            self._handle_greeting,
            self._handle_help,
            self._handle_critical_alerts,
            self._handle_at_risk,
            self._handle_mitigation_query,
            self._handle_forecast_query,
            self._handle_drug_query,
            self._handle_class_query,
            self._handle_summary,
            self._handle_search,
        ):
            result = handler(message, message_lower)
            if result is not None:
                return result

        # Fallback
        return self._fallback_response(message)

    # ------------------------------------------------------------------
    # Intent handlers
    # ------------------------------------------------------------------

    def _handle_greeting(self, message: str, msg_low: str) -> dict | None:
        greetings = ("hello", "hi", "hey", "good morning", "good afternoon", "good evening")
        if any(msg_low.startswith(g) for g in greetings) or msg_low in greetings:
            return {
                "response": (
                    "👋 Hello! I'm your **Drug Shortage Intelligence Assistant**. I can help you with:\n\n"
                    "- 📊 **Dashboard summaries** — overall risk landscape\n"
                    "- 💊 **Drug-specific analysis** — ask about any drug by name\n"
                    "- 🚨 **Alerts** — critical and high-risk shortage alerts\n"
                    "- 🛡️ **Mitigation strategies** — actionable recommendations\n"
                    "- 🔍 **Search** — find drugs by name or therapeutic class\n\n"
                    "How can I help you today?"
                ),
                "data": None,
                "suggestions": [
                    "Show me the dashboard summary",
                    "What drugs are at critical risk?",
                    "Tell me about Amoxicillin",
                ],
            }
        return None

    def _handle_help(self, message: str, msg_low: str) -> dict | None:
        if msg_low in ("help", "what can you do", "commands", "?"):
            return {
                "response": (
                    "## 🤖 How to Use This Chat\n\n"
                    "I understand natural-language questions about drug shortages. Here are some examples:\n\n"
                    "| Intent | Example |\n"
                    "|---|---|\n"
                    "| Dashboard | *\"Show me the dashboard summary\"* |\n"
                    "| At-risk drugs | *\"What drugs are at risk of shortage?\"* |\n"
                    "| Critical alerts | *\"Show me critical alerts\"* |\n"
                    "| Drug details | *\"Tell me about Amoxicillin\"* |\n"
                    "| Mitigation | *\"What should we do about Lisinopril?\"* |\n"
                    "| Class search | *\"What are the risks for cardiovascular drugs?\"* |\n"
                    "| Search | *\"Search for metformin\"* |\n"
                ),
                "data": None,
                "suggestions": [
                    "What drugs are at risk?",
                    "Show me critical alerts",
                    "Dashboard summary",
                ],
            }
        return None

    def _handle_critical_alerts(self, message: str, msg_low: str) -> dict | None:
        alert_patterns = (
            "critical alert", "show me alert", "active alert", "alerts",
            "critical risk", "high risk alert", "urgent", "emergenc",
        )
        if not any(p in msg_low for p in alert_patterns):
            return None

        try:
            alerts = self.db.get_alerts(limit=10)
        except Exception:
            alerts = []

        if not alerts:
            return {
                "response": "✅ **No active alerts at this time.** All monitored drugs are within acceptable risk thresholds.",
                "data": {"alerts": []},
                "suggestions": ["Show me the dashboard summary", "What drugs are at risk?"],
            }

        # Build markdown table
        lines = ["## 🚨 Active Alerts\n"]
        lines.append("| Drug | Risk Tier | Shortage Prob. | Days Until Shortage |")
        lines.append("|---|---|---|---|")
        for a in alerts:
            name = a.get("drug_name") or a.get("generic_name", "Unknown")
            tier = a.get("risk_tier", "—")
            prob = a.get("shortage_probability", 0)
            days = a.get("days_until_shortage", "—")
            tier_emoji = {"Critical": "🔴", "High": "🟠", "Medium": "🟡", "Low": "🟢"}.get(tier, "⚪")
            lines.append(f"| {name} | {tier_emoji} {tier} | {prob * 100:.0f}% | {days} |")

        lines.append(f"\n*Showing top {len(alerts)} alerts sorted by severity.*")

        return {
            "response": "\n".join(lines),
            "data": {"alerts": alerts},
            "suggestions": [
                f"Tell me about {alerts[0].get('drug_name', 'the top drug')}",
                f"What should we do about {alerts[0].get('drug_name', 'the top drug')}?",
                "Show me the dashboard summary",
            ],
        }

    def _handle_at_risk(self, message: str, msg_low: str) -> dict | None:
        risk_patterns = (
            "at risk", "risk of shortage", "drugs at risk", "which drugs",
            "top risk", "highest risk", "most at risk",
        )
        if not any(p in msg_low for p in risk_patterns):
            return None

        try:
            predictions = self.db.get_all_predictions()
        except Exception:
            predictions = []

        if not predictions:
            return {
                "response": "ℹ️ No predictions are available yet. Run the prediction pipeline first.",
                "data": None,
                "suggestions": ["Show me the dashboard summary"],
            }

        # Sort by probability descending
        predictions.sort(key=lambda p: p.get("shortage_probability", 0), reverse=True)
        top = predictions[:10]

        lines = ["## 📊 Top At-Risk Drugs\n"]
        lines.append("| # | Drug | Risk Tier | Probability | Days to Shortage | Confidence |")
        lines.append("|---|---|---|---|---|---|")
        for i, p in enumerate(top, 1):
            name = p.get("drug_name") or p.get("generic_name", f"Drug #{p.get('drug_id', '?')}")
            tier = p.get("risk_tier", "—")
            prob = p.get("shortage_probability", 0)
            days = p.get("days_until_shortage", "—")
            conf = p.get("confidence_score", 0)
            tier_emoji = {"Critical": "🔴", "High": "🟠", "Medium": "🟡", "Low": "🟢"}.get(tier, "⚪")
            lines.append(f"| {i} | {name} | {tier_emoji} {tier} | {prob * 100:.0f}% | {days} | {conf * 100:.0f}% |")

        lines.append(f"\n*Showing top {len(top)} of {len(predictions)} monitored drugs.*")

        return {
            "response": "\n".join(lines),
            "data": {"drugs": top},
            "suggestions": [
                f"Tell me about {top[0].get('drug_name', 'the first drug')}",
                "Show me critical alerts",
                "What should we do about the top risk drug?",
            ],
        }

    def _handle_mitigation_query(self, message: str, msg_low: str) -> dict | None:
        mitigation_patterns = (
            "what should we do", "what can we do", "how to mitigate",
            "mitigation", "recommend", "action plan", "what do we do",
            "how to handle", "how to address", "strategy for",
        )
        if not any(p in msg_low for p in mitigation_patterns):
            return None

        drug = self._extract_drug_reference(msg_low)
        if not drug:
            return {
                "response": (
                    "I'd be happy to generate mitigation recommendations! "
                    "Which drug are you asking about? Please mention the drug name."
                ),
                "data": None,
                "suggestions": ["What should we do about Amoxicillin?", "Show me critical alerts"],
            }

        return self._drug_mitigation_response(drug)

    def _handle_forecast_query(self, message: str, msg_low: str) -> dict | None:
        forecast_patterns = (
            "forecast for", "forecast of", "projection for", "projection of",
            "predict stock for", "predict stock of", "stock prediction for",
            "stock forecast for", "future stock of", "future stock for"
        )
        for p in forecast_patterns:
            if p in msg_low:
                drug_ref = msg_low.split(p, 1)[1].strip().rstrip("?.,!")
                if drug_ref:
                    return self._drug_forecast_response(drug_ref)
        return None

    def _handle_drug_query(self, message: str, msg_low: str) -> dict | None:
        drug_patterns = (
            "tell me about", "what about", "details on", "details for",
            "info on", "information about", "information on", "show me",
            "look up", "lookup", "analyze", "analysis of", "status of",
            "report on", "report for",
        )
        for p in drug_patterns:
            if p in msg_low:
                remainder = msg_low.split(p, 1)[1].strip().rstrip("?.,!")
                if remainder:
                    return self._drug_detail_response(remainder)

        return None

    def _handle_class_query(self, message: str, msg_low: str) -> dict | None:
        class_patterns = (
            "therapeutic class", "oncology", "cardiovascular", "anti-infect",
            "analgesic", "diabetes", "respiratory", "cns", "gastrointestinal",
            "class risk", "category",
        )
        matched_class = None
        for p in class_patterns:
            if p in msg_low:
                matched_class = p
                break
        if not matched_class:
            return None

        try:
            all_preds = self.db.get_all_predictions()
        except Exception:
            all_preds = []

        if not all_preds:
            return {
                "response": "ℹ️ No predictions available to filter by therapeutic class.",
                "data": None,
                "suggestions": ["Show me the dashboard summary"],
            }

        # Filter by class (fuzzy)
        filtered = [
            p for p in all_preds
            if matched_class in (p.get("therapeutic_class", "") or "").lower()
        ]

        if not filtered:
            # Return all and note the filter didn't match
            return {
                "response": (
                    f"I couldn't find drugs specifically classified under *{matched_class}*. "
                    f"Here's a general risk overview instead.\n\n"
                    + self._summary_table(all_preds[:10])
                ),
                "data": {"drugs": all_preds[:10]},
                "suggestions": ["What drugs are at risk?", "Show me critical alerts"],
            }

        filtered.sort(key=lambda p: p.get("shortage_probability", 0), reverse=True)
        return {
            "response": (
                f"## 💊 Risk Analysis — *{matched_class.title()}* Drugs\n\n"
                + self._summary_table(filtered[:10])
                + f"\n*{len(filtered)} drugs found in this class.*"
            ),
            "data": {"drugs": filtered[:10]},
            "suggestions": [
                f"Tell me about {filtered[0].get('drug_name', 'the top drug')}",
                "Show me critical alerts",
            ],
        }

    def _handle_summary(self, message: str, msg_low: str) -> dict | None:
        summary_patterns = (
            "dashboard", "summary", "overview", "overall", "executive",
            "how are things", "current status", "big picture",
        )
        if not any(p in msg_low for p in summary_patterns):
            return None

        try:
            summary = self.db.get_dashboard_summary()
        except Exception:
            summary = {}

        if not summary:
            return {
                "response": "ℹ️ Dashboard data is not available yet. Please run the prediction pipeline.",
                "data": None,
                "suggestions": ["What drugs are at risk?"],
            }

        total = summary.get("total_drugs", 0)
        active = summary.get("active_shortages", 0)
        critical = summary.get("critical_alerts", 0)
        avg_risk = summary.get("avg_risk_score", 0)
        dist = summary.get("risk_distribution", {})

        lines = [
            "## 📊 Executive Dashboard Summary\n",
            f"| Metric | Value |",
            f"|---|---|",
            f"| Total Drugs Monitored | **{total}** |",
            f"| Active Shortages | **{active}** |",
            f"| Critical Alerts | **🔴 {critical}** |",
            f"| Average Risk Score | **{avg_risk:.1%}** |",
            f"",
            f"### Risk Distribution",
            f"| Tier | Count |",
            f"|---|---|",
            f"| 🔴 Critical | {dist.get('Critical', 0)} |",
            f"| 🟠 High | {dist.get('High', 0)} |",
            f"| 🟡 Medium | {dist.get('Medium', 0)} |",
            f"| 🟢 Low | {dist.get('Low', 0)} |",
        ]

        top_drugs = summary.get("top_at_risk_drugs", [])
        if top_drugs:
            lines.append("\n### Top At-Risk Drugs")
            lines.append("| Drug | Probability | Tier |")
            lines.append("|---|---|---|")
            for d in top_drugs[:5]:
                name = d.get("drug_name", d.get("generic_name", "Unknown"))
                prob = d.get("shortage_probability", 0)
                tier = d.get("risk_tier", "—")
                lines.append(f"| {name} | {prob * 100:.0f}% | {tier} |")

        return {
            "response": "\n".join(lines),
            "data": summary,
            "suggestions": [
                "Show me critical alerts",
                "What drugs are at risk of shortage?",
                "Tell me about the top risk drug",
            ],
        }

    def _handle_search(self, message: str, msg_low: str) -> dict | None:
        search_patterns = ("search", "find", "look for", "locate")
        for p in search_patterns:
            if msg_low.startswith(p):
                query = msg_low.replace(p, "", 1).strip().rstrip("?.,!")
                if query:
                    return self._search_response(query)
        return None

    # ------------------------------------------------------------------
    # Response builders
    # ------------------------------------------------------------------

    def _drug_detail_response(self, drug_ref: str) -> dict:
        drug = self._find_drug(drug_ref)
        if not drug:
            return {
                "response": f"I couldn't find a drug matching **\"{drug_ref}\"**. Try a different name or NDC code.",
                "data": None,
                "suggestions": ["Search for " + drug_ref, "What drugs are at risk?"],
            }

        drug_id = drug["drug_id"]
        drug_name = drug.get("generic_name", "Unknown")

        try:
            prediction = self.db.get_latest_prediction(drug_id)
        except Exception:
            prediction = None

        try:
            supply_chain = self.db.get_supply_chain(drug_id, days=90)
        except Exception:
            supply_chain = []

        try:
            inventory = self.db.get_inventory(drug_id, days=90)
        except Exception:
            inventory = []

        lines = [f"## 💊 {drug_name}"]
        if drug.get("brand_name"):
            lines[0] += f" ({drug.get('brand_name')})"
        lines.append("")

        # Drug info table
        lines.append("| Property | Value |")
        lines.append("|---|---|")
        lines.append(f"| NDC Code | {drug.get('ndc_code', 'N/A')} |")
        lines.append(f"| Therapeutic Class | {drug.get('therapeutic_class', 'N/A')} |")
        lines.append(f"| Manufacturer | {drug.get('manufacturer', 'N/A')} |")
        lines.append(f"| Dosage Form | {drug.get('dosage_form', 'N/A')} |")
        lines.append(f"| Strength | {drug.get('strength', 'N/A')} |")
        lines.append(f"| Shortage Status | {drug.get('shortage_status', 'None')} |")

        if prediction:
            prob = prediction.get("shortage_probability", 0)
            tier = prediction.get("risk_tier", "Unknown")
            days = prediction.get("days_until_shortage", "—")
            conf = prediction.get("confidence_score", 0)
            tier_emoji = {"Critical": "🔴", "High": "🟠", "Medium": "🟡", "Low": "🟢"}.get(tier, "⚪")

            lines.append(f"\n### Risk Assessment")
            lines.append(f"| Metric | Value |")
            lines.append(f"|---|---|")
            lines.append(f"| Shortage Probability | **{prob * 100:.0f}%** |")
            lines.append(f"| Risk Tier | {tier_emoji} **{tier}** |")
            lines.append(f"| Days Until Shortage | **{days}** |")
            lines.append(f"| Confidence Score | {conf * 100:.0f}% |")

            # Explanation
            try:
                explanation = self.explanation_engine.generate_explanation(
                    prediction, drug, supply_chain, inventory
                )
                lines.append(f"\n### Analysis")
                lines.append(explanation.get("summary", ""))

                factors = explanation.get("detailed_factors", [])
                if factors:
                    lines.append(f"\n### Key Risk Factors")
                    lines.append("| Factor | Impact | Detail |")
                    lines.append("|---|---|---|")
                    for f in factors[:5]:
                        lines.append(
                            f"| {f['factor']} | {f['impact_level']} | {f['data_point']} |"
                        )
            except Exception:
                pass

        return {
            "response": "\n".join(lines),
            "data": {"drug": drug, "prediction": prediction},
            "suggestions": [
                f"What should we do about {drug_name}?",
                f"Show me the forecast for {drug_name}",
                "Show me critical alerts",
            ],
        }

    def _drug_mitigation_response(self, drug_ref: str) -> dict:
        drug = self._find_drug(drug_ref)
        if not drug:
            return {
                "response": f"I couldn't find a drug matching **\"{drug_ref}\"**. Please check the name.",
                "data": None,
                "suggestions": ["What drugs are at risk?", "Search for " + drug_ref],
            }

        drug_id = drug["drug_id"]
        drug_name = drug.get("generic_name", "Unknown")

        try:
            prediction = self.db.get_latest_prediction(drug_id)
        except Exception:
            prediction = None

        if not prediction:
            return {
                "response": f"No prediction data available for **{drug_name}**. Run the prediction pipeline first.",
                "data": None,
                "suggestions": ["Show me critical alerts", "What drugs are at risk?"],
            }

        try:
            supply_chain = self.db.get_supply_chain(drug_id, days=90)
        except Exception:
            supply_chain = []

        try:
            inventory = self.db.get_inventory(drug_id, days=90)
        except Exception:
            inventory = []

        explanation = self.explanation_engine.generate_explanation(
            prediction, drug, supply_chain, inventory
        )
        mitigation = self.mitigation_agent.generate_recommendations(
            prediction, drug, explanation
        )

        lines = [f"## 🛡️ Mitigation Plan — {drug_name}\n"]
        lines.append(f"**Urgency:** {mitigation['urgency_level']} | "
                      f"**Risk Tier:** {prediction.get('risk_tier', '—')} | "
                      f"**Probability:** {prediction.get('shortage_probability', 0) * 100:.0f}%\n")

        recs = mitigation.get("recommendations", [])
        for i, rec in enumerate(recs, 1):
            cat_emoji = {
                "Sourcing": "🔗", "Inventory": "📦",
                "Clinical": "🏥", "Communication": "📢",
            }.get(rec["category"], "▪️")
            lines.append(f"### {i}. {cat_emoji} {rec['title']}")
            lines.append(f"*Category: {rec['category']} | Priority: {rec['priority']}/5 | "
                          f"Timeline: {rec['timeline']}*\n")
            lines.append(rec["description"] + "\n")
            if rec.get("action_items"):
                for item in rec["action_items"]:
                    lines.append(f"- [ ] {item}")
            lines.append("")

        alts = mitigation.get("alternative_drugs", [])
        if alts:
            lines.append("### 💊 Therapeutic Alternatives")
            lines.append("| Drug | Equivalence | Availability | Notes |")
            lines.append("|---|---|---|---|")
            for a in alts:
                lines.append(
                    f"| {a['drug_name']} | {a['therapeutic_equivalence']} | "
                    f"{a['availability_status']} | {a['notes']} |"
                )

        return {
            "response": "\n".join(lines),
            "data": {"mitigation": mitigation, "prediction": prediction},
            "suggestions": [
                f"Tell me about {drug_name}",
                "Show me critical alerts",
                "What drugs are at risk?",
            ],
        }

    def _drug_forecast_response(self, drug_ref: str) -> dict:
        drug = self._find_drug(drug_ref)
        if not drug:
            return {
                "response": f"I couldn't find a drug matching **\"{drug_ref}\"**. Try a different name or NDC code.",
                "data": None,
                "suggestions": ["What drugs are at risk?", "Show me critical alerts"],
            }
        
        drug_id = drug["drug_id"]
        drug_name = drug.get("generic_name", "Unknown")
        
        try:
            prediction = self.db.get_latest_prediction(drug_id)
        except Exception:
            prediction = None
            
        if not prediction or not prediction.get("forecast_30d"):
            return {
                "response": f"No forecast data is available for **{drug_name}**.",
                "data": None,
                "suggestions": [f"Tell me about {drug_name}", "What drugs are at risk?"],
            }
            
        forecast = prediction["forecast_30d"]
        if isinstance(forecast, str):
            import json
            forecast = json.loads(forecast)
            
        start_stock = forecast[0]["predicted_stock"]
        end_stock = forecast[-1]["predicted_stock"]
        min_stock = min(f["predicted_stock"] for f in forecast)
        min_day = next(f["day"] for f in forecast if f["predicted_stock"] == min_stock)
        
        lines = [
            f"## 📈 30-Day Stock Forecast — {drug_name}",
            f"Assessment of projected inventory levels and stockout risks.\n",
            f"- **Starting Stock:** {start_stock:,.0f} units",
            f"- **Projected Ending Stock:** {end_stock:,.0f} units (change of {((end_stock - start_stock)/max(start_stock, 1)*100):+.1f}%)",
            f"- **Minimum Projected Stock:** {min_stock:,.0f} units on Day {min_day}",
            f"- **Risk Tier:** **{prediction.get('risk_tier', 'Low')}** (Shortage Probability: {prediction.get('shortage_probability', 0)*100:.0f}%)\n",
            f"### Forecast Timeline Highlights",
            f"| Day | Date | Predicted Stock | Lower Bound (85%) | Upper Bound (115%) |",
            f"|---|---|---|---|---|",
        ]
        
        intervals = [1, 5, 10, 15, 20, 25, 30]
        for f in forecast:
            if f["day"] in intervals:
                d_str = f.get("date", "—")
                pred = f["predicted_stock"]
                low = f.get("lower_bound", pred * 0.85)
                up = f.get("upper_bound", pred * 1.15)
                lines.append(f"| Day {f['day']} | {d_str} | {pred:,.0f} | {low:,.0f} | {up:,.0f} |")
                
        return {
            "response": "\n".join(lines),
            "data": {"forecast": forecast, "prediction": prediction},
            "suggestions": [
                f"What should we do about {drug_name}?",
                f"Tell me about {drug_name}",
                "Show me critical alerts"
            ]
        }

    def _search_response(self, query: str) -> dict:
        try:
            results = self.db.search_drugs(query)
        except Exception:
            results = []

        if not results:
            return {
                "response": f"No drugs found matching **\"{query}\"**.",
                "data": None,
                "suggestions": ["What drugs are at risk?", "Show me critical alerts"],
            }

        lines = [f"## 🔍 Search Results for \"{query}\"\n"]
        lines.append("| Drug | Therapeutic Class | Manufacturer | Status |")
        lines.append("|---|---|---|---|")
        for d in results[:15]:
            name = d.get("generic_name", "Unknown")
            tc = d.get("therapeutic_class", "—")
            mfg = d.get("manufacturer", "—")
            status = d.get("shortage_status", "Normal")
            lines.append(f"| {name} | {tc} | {mfg} | {status} |")

        lines.append(f"\n*{len(results)} result(s) found.*")

        return {
            "response": "\n".join(lines),
            "data": {"results": results},
            "suggestions": [
                f"Tell me about {results[0].get('generic_name', 'the first result')}",
                "What drugs are at risk?",
            ],
        }

    def _fallback_response(self, message: str) -> dict:
        # Try to find a drug name in the message
        drug = self._extract_drug_reference(message.lower())
        if drug:
            return self._drug_detail_response(drug)

        return {
            "response": (
                "I'm not sure I understood your question. Here are some things I can help with:\n\n"
                "- **\"What drugs are at risk of shortage?\"** — see the highest-risk drugs\n"
                "- **\"Tell me about [drug name]\"** — get detailed analysis\n"
                "- **\"What should we do about [drug name]?\"** — get mitigation recommendations\n"
                "- **\"Show me critical alerts\"** — view urgent alerts\n"
                "- **\"Dashboard summary\"** — executive overview\n"
            ),
            "data": None,
            "suggestions": [
                "What drugs are at risk?",
                "Show me critical alerts",
                "Dashboard summary",
            ],
        }

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _find_drug(self, name: str) -> dict | None:
        """Find a drug by name, NDC, ID, ordinal, or partial match."""
        name_clean = name.strip().rstrip("?.,!").strip()
        if not name_clean:
            return None

        name_lower = name_clean.lower()

        # 1. Check for ordinal/relative references (e.g. "the first drug", "top drug")
        ordinals = {
            "first": 0, "top": 0, "1st": 0, "number one": 0, "first one": 0, "top one": 0,
            "second": 1, "2nd": 1, "number two": 1, "second one": 1,
            "third": 2, "3rd": 2, "number three": 2, "third one": 2,
            "fourth": 3, "4th": 3, "number four": 3, "fourth one": 3,
            "fifth": 4, "5th": 4, "number five": 4, "fifth one": 4,
        }
        
        for key, idx in ordinals.items():
            if key in name_lower:
                try:
                    preds = self.db.get_all_predictions()
                    if preds and idx < len(preds):
                        target_id = preds[idx].get("drug_id")
                        if target_id:
                            target_drug = self.db.get_drug(target_id)
                            if target_drug:
                                return target_drug
                except Exception:
                    pass

        # 2. Check for ID references (e.g. "drug#55", "drug 55", "55", "#55", "id 55")
        id_match = re.search(r'(?:drug\s*#?|id\s*|#)\s*(\d+)', name_lower)
        if not id_match and name_clean.isdigit():
            id_match = re.match(r'^(\d+)$', name_clean)
            
        if id_match:
            try:
                drug_id = int(id_match.group(1))
                drug = self.db.get_drug(drug_id)
                if drug:
                    return drug
            except Exception:
                pass

        # 3. Try search
        try:
            results = self.db.search_drugs(name_clean)
            if results:
                return results[0]
        except Exception:
            pass

        # 4. Try all drugs and fuzzy-match
        try:
            all_drugs = self.db.get_all_drugs()
            for d in all_drugs:
                gn = (d.get("generic_name") or "").lower()
                bn = (d.get("brand_name") or "").lower()
                ndc = (d.get("ndc_code") or "").lower()
                if name_lower in gn or name_lower in bn or name_lower == ndc:
                    return d
        except Exception:
            pass

        return None

    def _extract_drug_reference(self, msg_low: str) -> str | None:
        """Try to extract a drug name from the message."""
        # Remove common question phrases
        removals = [
            "what should we do about", "what can we do about",
            "how to mitigate", "how to handle", "how to address",
            "mitigation for", "recommend for", "strategy for",
            "action plan for", "what do we do about",
        ]
        remainder = msg_low
        for r in removals:
            if r in remainder:
                remainder = remainder.split(r, 1)[1].strip()
                break

        remainder = remainder.rstrip("?.,!").strip()

        # Check if what remains looks like a drug name (at least 3 chars)
        if len(remainder) >= 3:
            drug = self._find_drug(remainder)
            if drug:
                return remainder

        return None

    @staticmethod
    def _summary_table(drugs: list[dict]) -> str:
        lines = ["| Drug | Probability | Risk Tier | Days to Shortage |"]
        lines.append("|---|---|---|---|")
        for d in drugs:
            name = d.get("drug_name") or d.get("generic_name", "Unknown")
            prob = d.get("shortage_probability", 0)
            tier = d.get("risk_tier", "—")
            days = d.get("days_until_shortage", "—")
            tier_emoji = {"Critical": "🔴", "High": "🟠", "Medium": "🟡", "Low": "🟢"}.get(tier, "⚪")
            lines.append(f"| {name} | {prob * 100:.0f}% | {tier_emoji} {tier} | {days} |")
        return "\n".join(lines)
