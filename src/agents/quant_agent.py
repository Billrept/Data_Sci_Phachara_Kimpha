"""Quantitative analysis agent for financial metrics extraction."""
import json
import re
from typing import Any, Dict, List, Optional

from langchain_core.messages import HumanMessage, SystemMessage

from src.llm_provider import append_no_think, clean_llm_response, get_llm
from src.tools.retrieval_tools import search_financial_data_with_sources

METRIC_KEYS = [
    "revenue",
    "gross_margin",
    "operating_margin",
    "net_margin",
    "net_profit",
    "roe",
    "current_ratio",
    "operating_cash_flow",
    "free_cash_flow",
    "debt_to_equity",
    "ocf_to_net_income",
]

SYSTEM_PROMPT = """Extract financial metrics from the report excerpts.

Target years: {year_hints}

Rules:
- Output JSON only.
- Auto-detect the most recent fiscal year and the immediately comparable previous year from the excerpts.
- Keep numbers grounded in the text only.
- Use units exactly as shown when possible: "M THB", "%", or "x".
- Keep the response compact. Use at most 2 sources per populated metric.
- Keep "notes" to one short sentence.
- Include source citations for every populated metric:
  "sources": [{{"page": 73, "item": "Statement of Comprehensive Income"}}]
- If a metric is unavailable, return null for that metric.
- Sentiment rules:
  - growth/change > 5 => positive
  - between -5 and 5 => neutral
  - < -5 => negative
  - debt_to_equity <= 1 => positive, >= 2 => negative
  - current_ratio >= 1.2 => positive, < 1 => negative
  - ocf_to_net_income >= 1 => positive, < 0.7 => negative

Return this schema exactly:
{{
  "fiscal_years": ["2024", "2023"],
  "revenue": {{
    "current_year": {{"value": 146371, "year": "2024", "unit": "M THB"}},
    "previous_year": {{"value": 118558, "year": "2023", "unit": "M THB"}},
    "growth_percent": 23.5,
    "sentiment": "positive",
    "sources": [{{"page": 73, "item": "Statement of Comprehensive Income"}}]
  }},
  "gross_margin": null,
  "operating_margin": null,
  "net_margin": null,
  "net_profit": null,
  "roe": null,
  "current_ratio": null,
  "operating_cash_flow": null,
  "free_cash_flow": null,
  "debt_to_equity": null,
  "ocf_to_net_income": null,
  "accrual_quality": {{
    "assessment": "strong|watch|weak|insufficient_data",
    "note": "...",
    "sources": []
  }},
  "trend_classification": "improving|stable|deteriorating|volatile",
  "overall_financial_health": "positive|mixed|negative",
  "confidence": "high|medium|low",
  "notes": "short summary"
}}
"""


class QuantAgent:
    def __init__(self, llm=None):
        self.llm = llm or get_llm(temperature=0.0, max_tokens=1600)

    def analyze(self) -> Dict[str, Any]:
        hits = search_financial_data_with_sources(
            (
                "sales revenue gross margin operating margin net margin net profit "
                "roe current ratio operating cash flow free cash flow debt to equity "
                "statement of comprehensive income statement of financial position "
                "statement of cash flows million baht"
            ),
            k=8,
        )
        if not hits:
            return self._minimal_response(
                "No relevant financial excerpts were retrieved from the index.",
                [{"page": "unknown", "item": "No retrieval hits"}],
                error="No retrieval hits",
            )

        context = self._format_hits(hits)[:7000]
        year_hints = ", ".join(self._extract_fiscal_years(context)) or "Auto-detect from excerpts"

        messages = [
            SystemMessage(content=SYSTEM_PROMPT.format(year_hints=year_hints)),
            HumanMessage(
                content=(
                    "Use the report excerpts below to extract the metrics.\n\n"
                    f"{context}\n\nReturn JSON only."
                )
            ),
        ]

        response = self.llm.invoke(append_no_think(messages))
        return self._parse_response(clean_llm_response(response), hits)

    def _format_hits(self, hits: List[Dict[str, Any]]) -> str:
        """Format retrieval hits into a citation-rich prompt context."""
        if not hits:
            return "No relevant financial excerpts found."

        blocks = []
        for index, hit in enumerate(hits, start=1):
            blocks.append(
                f"[Excerpt {index}] Page {hit['page']} | Section: {hit['section']} | "
                f"Category: {hit['category']}\n{hit['content']}"
            )
        return "\n\n---\n\n".join(blocks)

    def _extract_fiscal_years(self, text: str) -> List[str]:
        """Extract likely fiscal years from the retrieved context."""
        years = sorted(set(re.findall(r"\b(?:FY)?(20\d{2})\b", text)), reverse=True)
        return years[:2]

    def _parse_response(self, response: str, hits: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Parse the LLM response into a normalized structure."""
        fallback_sources = self._build_fallback_sources(hits)
        parsed = self._extract_json_payload(response)
        if parsed is not None:
            return self._normalize(parsed, fallback_sources)

        repaired = self._repair_json_response(response)
        repaired_parsed = self._extract_json_payload(repaired)
        if repaired_parsed is not None:
            return self._normalize(repaired_parsed, fallback_sources)

        raw = repaired if repaired and repaired != response else response
        return self._minimal_response(
            raw,
            fallback_sources,
            error=self._parse_failure_reason(raw),
        )

    def _extract_json_payload(self, text: str) -> Optional[Dict[str, Any]]:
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
                    "Rewrite this output as JSON for the quantitative schema. Return JSON only.\n\n"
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

    def _normalize(self, result: Dict[str, Any], fallback_sources: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Normalize metric names, populate defaults, and compute accrual checks."""
        normalized = {
            "fiscal_years": result.get("fiscal_years", []),
            "trend_classification": result.get("trend_classification", "stable"),
            "overall_financial_health": result.get("overall_financial_health", "mixed"),
            "confidence": result.get("confidence", "medium"),
            "notes": result.get("notes", ""),
        }

        aliases = {
            "revenue": ["revenue", "sales_revenue", "sales", "total_revenue"],
            "gross_margin": ["gross_margin", "gross_margin_percent"],
            "operating_margin": ["operating_margin", "operating_margin_percent"],
            "net_margin": ["net_margin", "net_margin_percent"],
            "net_profit": ["net_profit", "profit", "net_income"],
            "roe": ["roe", "return_on_equity"],
            "current_ratio": ["current_ratio"],
            "operating_cash_flow": ["operating_cash_flow", "cash_from_operations", "ocf"],
            "free_cash_flow": ["free_cash_flow", "fcf"],
            "debt_to_equity": ["debt_to_equity", "de_ratio", "d_e_ratio"],
            "ocf_to_net_income": ["ocf_to_net_income", "ocf_net_income_ratio"],
        }

        for metric_key in METRIC_KEYS:
            metric = None
            for alias in aliases[metric_key]:
                if alias in result:
                    metric = result[alias]
                    break
            normalized[metric_key] = self._normalize_metric(metric, fallback_sources)

        normalized["accrual_quality"] = self._normalize_accrual_quality(
            result.get("accrual_quality"),
            normalized,
            fallback_sources,
        )

        normalized["sources"] = self._collect_sources(normalized, fallback_sources)
        return normalized

    def _normalize_metric(
        self,
        metric: Optional[Dict[str, Any]],
        fallback_sources: List[Dict[str, Any]],
    ) -> Optional[Dict[str, Any]]:
        """Normalize one metric payload."""
        if not metric or not isinstance(metric, dict):
            return None

        normalized = dict(metric)
        normalized["sources"] = self._normalize_sources(metric.get("sources"), fallback_sources)

        if "change_percent" in normalized and "growth_percent" not in normalized:
            normalized["growth_percent"] = normalized["change_percent"]
        if "growth_percent" in normalized and "change_percent" not in normalized:
            normalized["change_percent"] = normalized["growth_percent"]
        return normalized

    def _normalize_accrual_quality(
        self,
        accrual_quality: Optional[Dict[str, Any]],
        normalized: Dict[str, Any],
        fallback_sources: List[Dict[str, Any]],
    ) -> Dict[str, Any]:
        """Normalize or derive accrual quality commentary."""
        metric = normalized.get("ocf_to_net_income")
        ratio_value = None

        if metric and isinstance(metric, dict):
            ratio_value = self._extract_current_value(metric)

        if ratio_value is None:
            ocf = normalized.get("operating_cash_flow")
            net_profit = normalized.get("net_profit")
            ocf_value = self._extract_current_value(ocf) if ocf else None
            net_profit_value = self._extract_current_value(net_profit) if net_profit else None
            if ocf_value is not None and net_profit_value not in (None, 0):
                ratio_value = round(float(ocf_value) / float(net_profit_value), 2)
                normalized["ocf_to_net_income"] = {
                    "current_year": {"value": ratio_value, "unit": "x"},
                    "sentiment": self._ratio_sentiment(ratio_value),
                    "sources": self._collect_sources_for_metrics([ocf, net_profit], fallback_sources),
                }

        if isinstance(accrual_quality, dict):
            payload = dict(accrual_quality)
            payload["sources"] = self._normalize_sources(accrual_quality.get("sources"), fallback_sources)
            if ratio_value is not None and not payload.get("note"):
                payload["note"] = f"OCF to net income ratio is {ratio_value}x."
            if ratio_value is not None and not payload.get("assessment"):
                payload["assessment"] = self._ratio_assessment(ratio_value)
            return payload

        if ratio_value is None:
            return {
                "assessment": "insufficient_data",
                "note": "Operating cash flow or net income data was not retrieved clearly enough to assess accrual quality.",
                "sources": fallback_sources[:2],
            }

        return {
            "assessment": self._ratio_assessment(ratio_value),
            "note": f"OCF to net income ratio is {ratio_value}x.",
            "sources": self._normalize_sources(
                normalized.get("ocf_to_net_income", {}).get("sources"),
                fallback_sources,
            ),
        }

    def _collect_sources(
        self,
        normalized: Dict[str, Any],
        fallback_sources: List[Dict[str, Any]],
    ) -> List[Dict[str, Any]]:
        """Collect unique sources across all populated metrics."""
        sources: List[Dict[str, Any]] = []
        seen = set()

        for metric_key in METRIC_KEYS:
            metric = normalized.get(metric_key)
            if not isinstance(metric, dict):
                continue
            for source in metric.get("sources", []):
                source_key = (source.get("page"), source.get("item"))
                if source_key in seen:
                    continue
                seen.add(source_key)
                sources.append(source)

        if not sources:
            return fallback_sources
        return sources

    def _collect_sources_for_metrics(
        self,
        metrics: List[Optional[Dict[str, Any]]],
        fallback_sources: List[Dict[str, Any]],
    ) -> List[Dict[str, Any]]:
        """Collect sources from a list of metric payloads."""
        sources: List[Dict[str, Any]] = []
        seen = set()

        for metric in metrics:
            if not isinstance(metric, dict):
                continue
            for source in metric.get("sources", []):
                source_key = (source.get("page"), source.get("item"))
                if source_key in seen:
                    continue
                seen.add(source_key)
                sources.append(source)

        return sources or fallback_sources

    def _normalize_sources(
        self,
        sources: Optional[List[Dict[str, Any]]],
        fallback_sources: List[Dict[str, Any]],
    ) -> List[Dict[str, Any]]:
        """Normalize metric citation payloads."""
        normalized: List[Dict[str, Any]] = []
        for source in sources or []:
            if not isinstance(source, dict):
                continue
            normalized.append(
                {
                    "page": source.get("page", "unknown"),
                    "item": source.get("item", source.get("section", "Report excerpt")),
                }
            )
        return normalized or fallback_sources[:2]

    def _build_fallback_sources(self, hits: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Build fallback citations from retrieval hits."""
        sources = []
        seen = set()
        for hit in hits:
            key = (hit["page"], hit["section"])
            if key in seen:
                continue
            seen.add(key)
            sources.append({"page": hit["page"], "item": hit["section"]})
        return sources[:4]

    def _extract_current_value(self, metric: Optional[Dict[str, Any]]) -> Optional[float]:
        """Extract a numeric current-year value from a metric."""
        if not metric or not isinstance(metric, dict):
            return None

        current = metric.get("current_year")
        if isinstance(current, dict):
            value = current.get("value")
        else:
            value = current

        try:
            return float(value)
        except (TypeError, ValueError):
            return None

    def _ratio_sentiment(self, ratio_value: float) -> str:
        """Map an accrual ratio to sentiment."""
        if ratio_value >= 1:
            return "positive"
        if ratio_value < 0.7:
            return "negative"
        return "neutral"

    def _ratio_assessment(self, ratio_value: float) -> str:
        """Map an accrual ratio to a quality assessment."""
        if ratio_value >= 1:
            return "strong"
        if ratio_value < 0.7:
            return "weak"
        return "watch"

    def _minimal_response(
        self,
        raw: str,
        fallback_sources: List[Dict[str, Any]],
        error: str = "",
    ) -> Dict[str, Any]:
        """Return a parse-safe fallback structure."""
        result = {
            "fiscal_years": [],
            "trend_classification": "stable",
            "overall_financial_health": "mixed",
            "confidence": "low",
            "notes": raw[:500] if raw else "",
            "accrual_quality": {
                "assessment": "insufficient_data",
                "note": "Failed to parse structured quant output.",
                "sources": fallback_sources[:2],
            },
            "sources": fallback_sources,
            "error": error or "Parse failed",
            "raw": raw[:2000] if raw else "",
        }
        for metric_key in METRIC_KEYS:
            result[metric_key] = None
        return result

    def get_summary(self, analysis: Dict[str, Any]) -> str:
        """Build a compact human-readable summary."""
        if "error" in analysis:
            return f"Error: {analysis['error']}"

        parts = []

        revenue = analysis.get("revenue")
        if revenue and isinstance(revenue, dict) and "growth_percent" in revenue:
            parts.append(f"Revenue: {revenue['growth_percent']:+.1f}%")

        net_profit = analysis.get("net_profit")
        if net_profit and isinstance(net_profit, dict) and "growth_percent" in net_profit:
            parts.append(f"Profit: {net_profit['growth_percent']:+.1f}%")

        debt = analysis.get("debt_to_equity")
        if debt and isinstance(debt, dict):
            current = debt.get("current_year", {})
            value = current.get("value") if isinstance(current, dict) else current
            if value is not None:
                parts.append(f"D/E: {value}x")

        accrual = analysis.get("accrual_quality", {})
        if isinstance(accrual, dict):
            parts.append(f"Accrual: {str(accrual.get('assessment', 'unknown')).upper()}")

        parts.append(
            f"Health: {str(analysis.get('overall_financial_health', 'unknown')).upper()}"
        )
        return " | ".join(parts)


if __name__ == "__main__":
    result = QuantAgent().analyze()
    print(json.dumps(result, indent=2))
