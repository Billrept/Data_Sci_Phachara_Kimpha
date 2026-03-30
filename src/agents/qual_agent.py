"""Qualitative analysis agent for narrative content."""
import json
import re
from typing import Any, Dict, List, Optional

from langchain_core.messages import HumanMessage, SystemMessage

from src.config import NEGATIVE_KEYWORDS, POSITIVE_KEYWORDS
from src.llm_provider import append_no_think, clean_llm_response, get_llm
from src.tools.retrieval_tools import search_narrative_content_with_sources

THAI_CORPORATE_PATTERNS = {
    "บริษัทยังคงมุ่งมั่น": "Deflection through commitment language",
    "ปัจจัยภายนอก": "Blame-shifting to external factors",
    "ปรับโครงสร้าง": "Operational problems masked as restructuring",
}

SYSTEM_PROMPT = """Analyze the MD&A and narrative sections of a Thai 56-1 One Report.

Be skeptical. Companies often use positive language to soften bad news.

Watch for:
- "Despite challenges" => performance weakness or excuse framing
- "We remain committed" => deflection
- "Headwinds" => management excuse
- "Restructuring" / "ปรับโครงสร้าง" => underlying operational problems
- "ปัจจัยภายนอก" => blame-shifting
- "บริษัทยังคงมุ่งมั่น" => commitment language instead of evidence

Rules:
- Output JSON only.
- Cite page numbers for quotes and pattern matches.
- Distinguish facts from interpretation.
- Use only the supplied excerpts.
- Keep the response compact.
- Limit each list to at most 3 items.
- Limit source_quotes to at most 2 per section and keep each quote short.

Return this schema exactly:
{{
  "overall_sentiment": "POSITIVE|NEGATIVE|MIXED",
  "confidence_score": 0.0,
  "corporate_speak_detected": true,
  "thai_patterns_detected": [
    {{"pattern": "ปัจจัยภายนอก", "interpretation": "Blame-shifting", "page": 42, "quote": "..."}}
  ],
  "ceo_message": {{
    "tone": "optimistic|cautious|pessimistic|neutral|defensive",
    "stated_sentiment": "...",
    "actual_sentiment": "...",
    "disconnect_detected": true,
    "key_claims": ["..."],
    "hidden_negatives": ["..."],
    "notable_quotes": ["..."],
    "source_quotes": [{{"page": 12, "section": "Management Message", "quote": "..."}}]
  }},
  "business_outlook": {{
    "sentiment": "POSITIVE|NEGATIVE|MIXED",
    "confidence_score": 0.0,
    "key_drivers": ["..."],
    "reasoning": "...",
    "source_quotes": [{{"page": 40, "section": "Management Discussion and Analysis", "quote": "..."}}]
  }},
  "risk_factors": {{
    "severity": "HIGH|MEDIUM|LOW",
    "key_risks": ["..."],
    "management_response": "confident|defensive|transparent|evasive|unclear",
    "mitigation_quality": "strong|adequate|weak|absent",
    "red_flags": ["..."],
    "source_quotes": [{{"page": 58, "section": "Risk Factors", "quote": "..."}}]
  }},
  "consistency_with_numbers": "ALIGNED|MINOR_GAP|MAJOR_DISCONNECT",
  "key_drivers": ["..."],
  "reasoning": "...",
  "analyst_concerns": ["..."],
  "source_quotes": [{{"page": 58, "section": "Risk Factors", "quote": "..."}}]
}}
"""


class QualAgent:
    def __init__(self, llm=None):
        self.llm = llm or get_llm(temperature=0.0, max_tokens=1800)
        self.positive_keywords = POSITIVE_KEYWORDS
        self.negative_keywords = NEGATIVE_KEYWORDS

    def analyze(self) -> Dict[str, Any]:
        queries = [
            "CEO message chairman letter shareholders management discussion",
            "risk factors challenges outlook strategy external factors restructuring",
        ]

        hits: List[Dict[str, Any]] = []
        for query in queries:
            hits.extend(search_narrative_content_with_sources(query, k=4))

        hits = self._dedupe_hits(hits)[:8]
        if not hits:
            return self._minimal_response(
                "No relevant narrative excerpts were retrieved from the index.",
                [{"page": "unknown", "section": "No retrieval hits", "quote": ""}],
                error="No retrieval hits",
            )

        context = self._format_hits(hits)[:7000]

        messages = [
            SystemMessage(content=SYSTEM_PROMPT),
            HumanMessage(
                content=(
                    "Analyze these report excerpts.\n\n"
                    f"{context}\n\nReturn JSON only."
                )
            ),
        ]

        response = self.llm.invoke(append_no_think(messages))
        content = clean_llm_response(response)
        fallback_quotes = self._fallback_quotes(hits)

        parsed = self._extract_json_payload(content)
        if parsed is None:
            repaired = self._repair_json_response(content)
            parsed = self._extract_json_payload(repaired)
            if parsed is None:
                raw = repaired if repaired and repaired != content else content
                result = self._minimal_response(
                    raw,
                    fallback_quotes,
                    error=self._parse_failure_reason(raw),
                )
            else:
                result = self._normalize_response(parsed, fallback_quotes)
        else:
            result = self._normalize_response(parsed, fallback_quotes)

        result["keyword_validation"] = self._keyword_analysis(context)
        result["validation_check"] = self._validate_analysis(result)
        result["thai_patterns_detected"] = self._merge_thai_patterns(
            result.get("thai_patterns_detected", []),
            hits,
        )
        result["corporate_speak_detected"] = bool(
            result.get("corporate_speak_detected") or result["thai_patterns_detected"]
        )
        return result

    def _dedupe_hits(self, hits: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Deduplicate retrieval hits by page and content prefix."""
        deduped = []
        seen = set()
        for hit in hits:
            key = (hit["page"], hit["section"], hit["content"][:120])
            if key in seen:
                continue
            seen.add(key)
            deduped.append(hit)
        filtered = [hit for hit in deduped if not self._is_low_signal_hit(hit)]
        return filtered or deduped

    def _is_low_signal_hit(self, hit: Dict[str, Any]) -> bool:
        """Filter likely table-of-contents or index-style chunks."""
        content = str(hit.get("content", ""))
        lower = content.lower()
        lines = [line.strip() for line in content.splitlines() if line.strip()]
        sample_lines = lines[:20]
        heading_like = sum(
            1
            for line in sample_lines
            if len(line.split()) <= 10 and re.search(r"\d+$", line)
        )

        toc_markers = (
            ("contents" in lower and "message from" in lower)
            or ("part 1" in lower and "operating results" in lower)
        )
        is_heading_dense = bool(sample_lines) and (heading_like / len(sample_lines)) >= 0.45
        return toc_markers or is_heading_dense

    def _extract_json_payload(self, text: str) -> Optional[Dict[str, Any]]:
        """Extract the first JSON object found in a response string."""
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
                    "Rewrite this output as JSON for the qualitative schema. Return JSON only.\n\n"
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

    def _format_hits(self, hits: List[Dict[str, Any]]) -> str:
        """Format narrative hits for the prompt."""
        if not hits:
            return "No relevant narrative excerpts found."

        blocks = []
        for index, hit in enumerate(hits, start=1):
            blocks.append(
                f"[Excerpt {index}] Page {hit['page']} | Section: {hit['section']} | "
                f"Category: {hit['category']}\n{hit['content']}"
            )
        return "\n\n---\n\n".join(blocks)

    def _fallback_quotes(self, hits: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Create fallback quote metadata from retrieval hits."""
        quotes = []
        for hit in hits[:4]:
            quotes.append(
                {
                    "page": hit["page"],
                    "section": hit["section"],
                    "quote": hit["content"][:240].strip(),
                }
            )
        return quotes

    def _normalize_response(
        self,
        parsed: Dict[str, Any],
        fallback_quotes: List[Dict[str, Any]],
    ) -> Dict[str, Any]:
        """Normalize the LLM response into the expected structure."""
        defaults = {
            "overall_sentiment": "MIXED",
            "confidence_score": 0.5,
            "corporate_speak_detected": False,
            "thai_patterns_detected": [],
            "consistency_with_numbers": "MINOR_GAP",
            "key_drivers": [],
            "reasoning": "",
            "analyst_concerns": [],
            "source_quotes": fallback_quotes[:2],
            "ceo_message": {
                "tone": "neutral",
                "stated_sentiment": "unknown",
                "actual_sentiment": "unknown",
                "disconnect_detected": False,
                "key_claims": [],
                "hidden_negatives": [],
                "notable_quotes": [],
                "source_quotes": fallback_quotes[:2],
            },
            "business_outlook": {
                "sentiment": "MIXED",
                "confidence_score": 0.5,
                "key_drivers": [],
                "reasoning": "",
                "source_quotes": fallback_quotes[:2],
            },
            "risk_factors": {
                "severity": "MEDIUM",
                "key_risks": [],
                "management_response": "unclear",
                "mitigation_quality": "adequate",
                "red_flags": [],
                "source_quotes": fallback_quotes[:2],
            },
        }

        result = dict(parsed)
        for key, value in defaults.items():
            if key not in result:
                result[key] = value

        for field in ("source_quotes",):
            result[field] = self._normalize_quotes(result.get(field), fallback_quotes)

        result["ceo_message"] = self._normalize_section(
            result.get("ceo_message"),
            defaults["ceo_message"],
            fallback_quotes,
        )
        result["business_outlook"] = self._normalize_section(
            result.get("business_outlook"),
            defaults["business_outlook"],
            fallback_quotes,
        )
        result["risk_factors"] = self._normalize_section(
            result.get("risk_factors"),
            defaults["risk_factors"],
            fallback_quotes,
        )
        return result

    def _normalize_section(
        self,
        section: Optional[Dict[str, Any]],
        defaults: Dict[str, Any],
        fallback_quotes: List[Dict[str, Any]],
    ) -> Dict[str, Any]:
        """Normalize nested section payloads."""
        normalized = dict(defaults)
        if isinstance(section, dict):
            normalized.update(section)
        normalized["source_quotes"] = self._normalize_quotes(
            normalized.get("source_quotes"),
            fallback_quotes,
        )
        return normalized

    def _normalize_quotes(
        self,
        quotes: Optional[List[Dict[str, Any]]],
        fallback_quotes: List[Dict[str, Any]],
    ) -> List[Dict[str, Any]]:
        """Normalize citation quotes."""
        normalized = []
        for quote in quotes or []:
            if not isinstance(quote, dict):
                continue
            normalized.append(
                {
                    "page": quote.get("page", "unknown"),
                    "section": quote.get("section", "Report excerpt"),
                    "quote": quote.get("quote", "").strip(),
                }
            )
        return normalized or fallback_quotes[:2]

    def _merge_thai_patterns(
        self,
        model_patterns: List[Dict[str, Any]],
        hits: List[Dict[str, Any]],
    ) -> List[Dict[str, Any]]:
        """Merge model-detected Thai patterns with deterministic pattern matching."""
        merged = []
        seen = set()

        for pattern in model_patterns or []:
            if not isinstance(pattern, dict):
                continue
            key = (pattern.get("pattern"), pattern.get("page"))
            if key in seen:
                continue
            seen.add(key)
            merged.append(pattern)

        for hit in hits:
            content = hit["content"]
            for phrase, interpretation in THAI_CORPORATE_PATTERNS.items():
                if phrase not in content:
                    continue
                quote = self._extract_quote(content, phrase)
                key = (phrase, hit["page"])
                if key in seen:
                    continue
                seen.add(key)
                merged.append(
                    {
                        "pattern": phrase,
                        "interpretation": interpretation,
                        "page": hit["page"],
                        "quote": quote,
                    }
                )

        return merged

    def _extract_quote(self, text: str, phrase: str, window: int = 120) -> str:
        """Extract a local quote around a matched phrase."""
        start = max(text.find(phrase) - window // 2, 0)
        end = start + window
        return text[start:end].strip()

    def _minimal_response(
        self,
        raw: str,
        fallback_quotes: List[Dict[str, Any]],
        error: str = "",
    ) -> Dict[str, Any]:
        """Fallback response when structured parsing fails."""
        return {
            "overall_sentiment": "UNKNOWN",
            "confidence_score": 0.0,
            "corporate_speak_detected": False,
            "thai_patterns_detected": [],
            "consistency_with_numbers": "UNKNOWN",
            "ceo_message": {
                "tone": "unknown",
                "stated_sentiment": "unknown",
                "actual_sentiment": "unknown",
                "disconnect_detected": False,
                "key_claims": [],
                "hidden_negatives": [],
                "notable_quotes": [],
                "source_quotes": fallback_quotes[:2],
            },
            "business_outlook": {
                "sentiment": "UNKNOWN",
                "confidence_score": 0.0,
                "key_drivers": [],
                "reasoning": "",
                "source_quotes": fallback_quotes[:2],
            },
            "risk_factors": {
                "severity": "UNKNOWN",
                "key_risks": [],
                "management_response": "unknown",
                "mitigation_quality": "unknown",
                "red_flags": [],
                "source_quotes": fallback_quotes[:2],
            },
            "key_drivers": [],
            "reasoning": raw[:500] if raw else "",
            "analyst_concerns": [],
            "source_quotes": fallback_quotes,
            "error": error or "Parse failed",
            "raw_response": raw[:2000] if raw else "",
        }

    def _keyword_analysis(self, text: str) -> Dict[str, Any]:
        """Run lightweight keyword-based validation over the retrieved excerpts."""
        text_lower = text.lower()
        pos_found = [kw for kw in self.positive_keywords if kw.lower() in text_lower]
        neg_found = [kw for kw in self.negative_keywords if kw.lower() in text_lower]

        total = len(pos_found) + len(neg_found)
        ratio = len(pos_found) / total if total > 0 else 0.5

        if ratio > 0.6:
            sentiment = "POSITIVE"
        elif ratio < 0.4:
            sentiment = "NEGATIVE"
        else:
            sentiment = "MIXED"

        return {
            "positive_keywords_found": len(pos_found),
            "negative_keywords_found": len(neg_found),
            "positive_examples": pos_found[:5],
            "negative_examples": neg_found[:5],
            "sentiment_ratio": round(ratio, 2),
            "keyword_sentiment": sentiment,
        }

    def _validate_analysis(self, result: Dict[str, Any]) -> Dict[str, Any]:
        """Compare keyword sentiment to the LLM narrative sentiment."""
        llm_sent = result.get("overall_sentiment", "UNKNOWN")
        kw_sent = result.get("keyword_validation", {}).get("keyword_sentiment", "UNKNOWN")

        if llm_sent == kw_sent:
            alignment = "ALIGNED"
            adjustment = 0
        elif llm_sent == "MIXED" or kw_sent == "MIXED":
            alignment = "PARTIAL"
            adjustment = -0.1
        else:
            alignment = "DIVERGENT"
            adjustment = -0.2

        return {
            "llm_sentiment": llm_sent,
            "keyword_sentiment": kw_sent,
            "alignment": alignment,
            "confidence_adjustment": adjustment,
            "note": "Divergent signals may indicate corporate speak." if alignment == "DIVERGENT" else "",
        }

    def get_summary(self, analysis: Dict[str, Any]) -> str:
        """Build a compact qualitative summary."""
        if "error" in analysis:
            return f"Error: {analysis['error']}"

        parts = [f"Sentiment: {analysis.get('overall_sentiment', 'UNKNOWN')}"]

        if analysis.get("corporate_speak_detected"):
            parts.append("Corporate Speak")

        ceo = analysis.get("ceo_message", {})
        if ceo:
            parts.append(f"CEO: {ceo.get('tone', 'unknown')}")
            if ceo.get("disconnect_detected"):
                parts.append("Disconnect")

        risks = analysis.get("risk_factors", {})
        if risks:
            parts.append(f"Risk: {risks.get('severity', 'unknown')}")

        return " | ".join(parts)


if __name__ == "__main__":
    result = QualAgent().analyze()
    print(json.dumps(result, indent=2, default=str))
