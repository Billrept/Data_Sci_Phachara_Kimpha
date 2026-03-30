"""Judge agent for synthesizing the final investment verdict."""
import json
import re
from typing import Any, Dict, List, Tuple

from langchain_core.messages import HumanMessage, SystemMessage

from src.llm_provider import append_no_think, clean_llm_response, get_llm

DECISION_MATRIX = {
    ("positive", "positive"): ("POSITIVE", "Financials and narrative aligned positively"),
    ("positive", "negative"): ("MIXED", "Good numbers but management sees headwinds"),
    ("positive", "mixed"): ("MIXED", "Good numbers with some concerns"),
    ("negative", "positive"): ("MIXED", "CEO optimistic but numbers weak"),
    ("negative", "negative"): ("NEGATIVE", "Both financials and outlook are concerning"),
    ("negative", "mixed"): ("NEGATIVE", "Weak numbers with uncertain outlook"),
    ("mixed", "positive"): ("MIXED", "Mixed results but constructive narrative"),
    ("mixed", "negative"): ("MIXED", "Mixed results with concerning narrative"),
    ("mixed", "mixed"): ("MIXED", "Both show mixed signals"),
}

SYSTEM_PROMPT = """Synthesize research from quantitative and qualitative analysts.

Rules:
- Output JSON only.
- Preserve the matrix direction unless the evidence clearly warrants a different signal.
- Use one of these trend classifications exactly: improving, stable, deteriorating, volatile.
- Explicitly flag accrual quality mismatches when operating cash flow does not support earnings.
- Keep the response compact.
- Limit positives, negatives, and watch_items to at most 3 bullets each.

Return this schema exactly:
{
  "final_signal": "POSITIVE|NEGATIVE|MIXED",
  "signal_emoji": "🟢|🔴|🟡",
  "confidence": "high|medium|low",
  "trend_classification": "improving|stable|deteriorating|volatile",
  "accrual_quality_check": {
    "status": "aligned|watch|mismatch|insufficient_data",
    "note": "..."
  },
  "consistency_check": {
    "is_aligned": true,
    "discrepancy_notes": "..."
  },
  "key_findings": {
    "positives": ["..."],
    "negatives": ["..."],
    "watch_items": ["..."]
  },
  "recommendation": "...",
  "summary": "One-line summary"
}
"""


class JudgeAgent:
    def __init__(self, llm=None):
        self.llm = llm or get_llm(temperature=0.0, max_tokens=1000)

    def _extract_signal(self, analysis: Dict[str, Any], analysis_type: str) -> str:
        if analysis_type == "quant":
            return str(analysis.get("overall_financial_health", "mixed"))
        if analysis_type == "qual":
            return str(analysis.get("overall_sentiment", "mixed"))
        return "mixed"

    def _get_matrix_decision(self, quant: str, qual: str) -> Tuple[str, str]:
        return DECISION_MATRIX.get((quant.lower(), qual.lower()), ("MIXED", "Unable to determine"))

    def _summarize_quant(self, quant: Dict[str, Any]) -> str:
        parts = []

        revenue = quant.get("revenue", {})
        if isinstance(revenue, dict):
            parts.append(f"Revenue: {revenue.get('growth_percent', 'N/A')}% YoY")

        net_profit = quant.get("net_profit", {})
        if isinstance(net_profit, dict):
            parts.append(f"Net Profit: {net_profit.get('growth_percent', 'N/A')}% YoY")

        debt = quant.get("debt_to_equity", {})
        if isinstance(debt, dict):
            current = debt.get("current_year", {})
            value = current.get("value") if isinstance(current, dict) else current
            parts.append(f"D/E: {value if value is not None else 'N/A'}")

        accrual = quant.get("accrual_quality", {})
        if isinstance(accrual, dict):
            parts.append(f"Accrual: {accrual.get('assessment', 'unknown')}")

        parts.append(f"Trend: {quant.get('trend_classification', 'stable')}")
        parts.append(f"Overall: {quant.get('overall_financial_health', 'unknown')}")
        return "\n".join(parts) if parts else "No quantitative data"

    def _summarize_qual(self, qual: Dict[str, Any]) -> str:
        parts = [f"Sentiment: {qual.get('overall_sentiment', 'unknown')}"]

        if qual.get("corporate_speak_detected"):
            parts.append("Corporate speak detected")

        ceo = qual.get("ceo_message", {})
        if isinstance(ceo, dict):
            parts.append(f"CEO tone: {ceo.get('tone', 'unknown')}")
            if ceo.get("disconnect_detected"):
                parts.append("CEO/reality disconnect")

        risks = qual.get("risk_factors", {})
        if isinstance(risks, dict):
            parts.append(f"Risk severity: {risks.get('severity', 'unknown')}")

        return "\n".join(parts) if parts else "No qualitative data"

    def analyze(self, quant_analysis: Dict[str, Any], qual_analysis: Dict[str, Any]) -> Dict[str, Any]:
        quant_signal = self._extract_signal(quant_analysis, "quant")
        qual_signal = self._extract_signal(qual_analysis, "qual")
        matrix_signal, matrix_explanation = self._get_matrix_decision(quant_signal, qual_signal)
        accrual_check = self._detect_accrual_mismatch(quant_analysis)

        context = f"""
QUANT SUMMARY:
{self._summarize_quant(quant_analysis)}

QUAL SUMMARY:
{self._summarize_qual(qual_analysis)}

PRELIMINARY:
- Quant signal: {quant_signal.upper()}
- Qual signal: {qual_signal.upper()}
- Matrix signal: {matrix_signal}
- Matrix explanation: {matrix_explanation}
- Accrual quality: {accrual_check['status']} ({accrual_check['note']})
"""

        messages = [
            SystemMessage(content=SYSTEM_PROMPT),
            HumanMessage(content=f"Synthesize the final verdict.\n\n{context}\n\nReturn JSON only."),
        ]

        response = self.llm.invoke(append_no_think(messages))
        result = self._parse_response(clean_llm_response(response))
        result = self._normalize_response(result, matrix_signal, matrix_explanation, quant_analysis, accrual_check)

        result["input_signals"] = {
            "quant_signal": quant_signal,
            "qual_signal": qual_signal,
            "matrix_decision": matrix_signal,
        }
        return result

    def _parse_response(self, response: str) -> Dict[str, Any]:
        parsed = self._extract_json_payload(response)
        if parsed is not None:
            return parsed

        repaired = self._repair_json_response(response)
        repaired_parsed = self._extract_json_payload(repaired)
        if repaired_parsed is not None:
            return repaired_parsed

        raw = repaired if repaired and repaired != response else response
        return {"error": self._parse_failure_reason(raw), "raw": raw[:2000]}

    def _extract_json_payload(self, text: str) -> Dict[str, Any] | None:
        """Extract the first JSON object found in a string."""
        match = re.search(r"\{[\s\S]*\}", text)
        if not match:
            return None
        try:
            return json.loads(match.group())
        except json.JSONDecodeError:
            return None

    def _repair_json_response(self, raw: str) -> str:
        """Ask the model to rewrite freeform output into strict JSON."""
        repair_messages = [
            SystemMessage(
                content=(
                    "You are a strict JSON formatter. Return one valid JSON object only. "
                    "Do not include explanations, markdown, or chain-of-thought."
                )
            ),
            HumanMessage(
                content=(
                    "Rewrite this output as JSON for the judge schema. Return JSON only.\n\n"
                    f"{raw[:12000]}"
                )
            ),
        ]
        try:
            repaired = self.llm.invoke(append_no_think(repair_messages))
            return clean_llm_response(repaired)
        except Exception:
            return raw

    def _parse_failure_reason(self, raw: str) -> str:
        """Classify parse failures for easier debugging."""
        stripped = raw.lstrip()
        if stripped.startswith("{"):
            return "Parse failed: incomplete or invalid JSON from model"
        return "Parse failed"

    def _normalize_response(
        self,
        result: Dict[str, Any],
        matrix_signal: str,
        matrix_explanation: str,
        quant_analysis: Dict[str, Any],
        accrual_check: Dict[str, str],
    ) -> Dict[str, Any]:
        """Populate defaults and enforce the new verdict fields."""
        normalized = dict(result)

        normalized.setdefault("final_signal", matrix_signal)
        normalized.setdefault("signal_emoji", self._emoji_for_signal(normalized["final_signal"]))
        normalized.setdefault("confidence", "medium")
        normalized.setdefault(
            "trend_classification",
            quant_analysis.get("trend_classification", "stable"),
        )
        normalized.setdefault("accrual_quality_check", accrual_check)
        normalized.setdefault(
            "consistency_check",
            {
                "is_aligned": normalized["final_signal"] == matrix_signal,
                "discrepancy_notes": matrix_explanation,
            },
        )
        normalized.setdefault(
            "key_findings",
            {
                "positives": [],
                "negatives": [],
                "watch_items": [],
            },
        )
        normalized.setdefault("recommendation", matrix_explanation)
        normalized.setdefault("summary", matrix_explanation)

        key_findings = normalized.get("key_findings", {})
        if not isinstance(key_findings, dict):
            key_findings = {"positives": [], "negatives": [], "watch_items": []}
            normalized["key_findings"] = key_findings

        for field in ("positives", "negatives", "watch_items"):
            if field not in key_findings or not isinstance(key_findings[field], list):
                key_findings[field] = []

        if accrual_check["status"] in {"watch", "mismatch"} and accrual_check["note"] not in key_findings["watch_items"]:
            key_findings["watch_items"].append(accrual_check["note"])

        if normalized["signal_emoji"] not in {"🟢", "🟡", "🔴"}:
            normalized["signal_emoji"] = self._emoji_for_signal(normalized["final_signal"])

        return normalized

    def _emoji_for_signal(self, signal: str) -> str:
        """Map verdict signal to emoji."""
        return {
            "POSITIVE": "🟢",
            "MIXED": "🟡",
            "NEGATIVE": "🔴",
        }.get(signal.upper(), "🟡")

    def _detect_accrual_mismatch(self, quant_analysis: Dict[str, Any]) -> Dict[str, str]:
        """Flag earnings quality mismatches from the quant output."""
        accrual = quant_analysis.get("accrual_quality", {})
        if not isinstance(accrual, dict):
            return {
                "status": "insufficient_data",
                "note": "Accrual quality could not be assessed from the quant output.",
            }

        assessment = str(accrual.get("assessment", "insufficient_data")).lower()
        note = accrual.get("note") or "Accrual quality not provided."

        if assessment == "strong":
            return {"status": "aligned", "note": note}
        if assessment == "watch":
            return {"status": "watch", "note": note}
        if assessment == "weak":
            return {"status": "mismatch", "note": note}
        return {"status": "insufficient_data", "note": note}

    def get_verdict_display(self, analysis: Dict[str, Any]) -> str:
        """Render a text verdict display."""
        if "error" in analysis:
            return f"Error: {analysis['error']}"

        signal = analysis.get("final_signal", "UNKNOWN")
        emoji = analysis.get("signal_emoji", "?")
        confidence = analysis.get("confidence", "unknown")
        trend = analysis.get("trend_classification", "unknown")
        summary = analysis.get("summary", "No summary")

        lines = [
            "=" * 50,
            f"  {emoji} VERDICT: {signal}",
            f"  Confidence: {confidence.upper()}",
            f"  Trend: {str(trend).upper()}",
            "=" * 50,
            f"\n{summary}\n",
        ]

        key_findings = analysis.get("key_findings", {})
        if isinstance(key_findings, dict):
            if key_findings.get("positives"):
                lines.append("+ POSITIVES:")
                for item in key_findings["positives"]:
                    lines.append(f"  - {item}")
            if key_findings.get("negatives"):
                lines.append("\n- NEGATIVES:")
                for item in key_findings["negatives"]:
                    lines.append(f"  - {item}")
            if key_findings.get("watch_items"):
                lines.append("\n! WATCH:")
                for item in key_findings["watch_items"]:
                    lines.append(f"  - {item}")

        accrual_check = analysis.get("accrual_quality_check")
        if isinstance(accrual_check, dict):
            lines.append(f"\nACCRUAL QUALITY: {str(accrual_check.get('status', 'unknown')).upper()}")
            lines.append(f"  {accrual_check.get('note', '')}")

        consistency_check = analysis.get("consistency_check")
        if isinstance(consistency_check, dict):
            status = "Aligned" if consistency_check.get("is_aligned") else "Discrepancy"
            lines.append(f"\nCONSISTENCY: {status}")
            if consistency_check.get("discrepancy_notes"):
                lines.append(f"  {consistency_check['discrepancy_notes']}")

        if "recommendation" in analysis:
            lines.append(f"\nRECOMMENDATION:\n{analysis['recommendation']}")

        return "\n".join(lines)


def synthesize_verdict(quant: Dict[str, Any], qual: Dict[str, Any]) -> Dict[str, Any]:
    return JudgeAgent().analyze(quant, qual)


if __name__ == "__main__":
    mock_quant = {
        "revenue": {"growth_percent": 15.2, "sentiment": "positive"},
        "net_profit": {"growth_percent": -8.5, "sentiment": "negative"},
        "overall_financial_health": "mixed",
        "trend_classification": "volatile",
        "accrual_quality": {"assessment": "watch", "note": "OCF trails earnings."},
    }
    mock_qual = {
        "ceo_message": {"tone": "optimistic"},
        "risk_factors": {"severity": "medium"},
        "overall_sentiment": "positive",
    }

    judge = JudgeAgent()
    result = judge.analyze(mock_quant, mock_qual)
    print(judge.get_verdict_display(result))
