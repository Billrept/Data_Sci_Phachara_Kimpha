"""Interactive chat agent for grounded report Q&A."""
import json
import re
from typing import Any, Callable, Dict, List, Optional

from langchain_core.messages import HumanMessage, SystemMessage

from src.llm_provider import append_no_think, clean_llm_response, get_llm
from src.tools.retrieval_tools import search_with_sources

SYSTEM_PROMPT = """You are a financial-report research assistant for Thai 56-1 filings.

Rules:
- Answer only from the supplied report context.
- Always cite page numbers in the answer text when making factual claims.
- Mention the section when it materially helps the reader.
- Present financial values in standard format such as M THB, %, or x.
- If the report does not contain enough evidence, say so clearly.
- Separate document facts from your interpretation.
- Output JSON only.
- Keep the answer concise and limit sources to the most relevant 3.

Return this schema exactly:
{
  "answer": "...",
  "sources": [
    {
      "page": 73,
      "section": "Statement of Comprehensive Income",
      "category": "financial",
      "source": "report.pdf",
      "content": "short supporting excerpt"
    }
  ],
  "suggested_followups": ["...", "...", "...", "..."]
}
"""


class ChatAgent:
    """Interactive Q&A agent for financial document exploration."""

    def __init__(self, llm=None, retriever: Optional[Callable[[str, int], List[Dict[str, Any]]]] = None):
        self.llm = llm or get_llm(temperature=0.1, max_tokens=700)
        self.retriever = retriever or search_with_sources

    def ask(self, question: str, chat_history: Optional[List[Dict[str, Any]]] = None) -> Dict[str, Any]:
        """Return an answer, sources, and suggested follow-up questions."""
        history = chat_history or []
        hits = self.retriever(question, k=6)

        if not hits:
            return {
                "answer": "I could not find relevant passages in the indexed report for that question.",
                "sources": [],
                "suggested_followups": self.suggest_followups(question=question),
            }

        context = self._format_hits(hits)
        history_text = self._format_history(history)

        messages = [
            SystemMessage(content=SYSTEM_PROMPT),
            HumanMessage(
                content=(
                    f"Conversation history:\n{history_text}\n\n"
                    f"User question: {question}\n\n"
                    f"Report context:\n{context}\n\n"
                    "Return JSON only."
                )
            ),
        ]

        response = self.llm.invoke(append_no_think(messages))
        content = clean_llm_response(response)
        fallback_sources = self._fallback_sources(hits)

        try:
            match = re.search(r"\{[\s\S]*\}", content)
            if not match:
                return self._fallback_answer(content, fallback_sources, question)

            parsed = json.loads(match.group())
            return self._normalize_answer(parsed, fallback_sources, question)
        except json.JSONDecodeError:
            return self._fallback_answer(content, fallback_sources, question)

    @staticmethod
    def suggest_followups(
        question: str = "",
        quant_result: Optional[Dict[str, Any]] = None,
        qual_result: Optional[Dict[str, Any]] = None,
    ) -> List[str]:
        """Generate practical follow-up questions for the UI."""
        suggestions: List[str] = []

        revenue = (quant_result or {}).get("revenue", {})
        if isinstance(revenue, dict) and revenue:
            suggestions.append("What drove the revenue change by segment or business line?")

        gross_margin = (quant_result or {}).get("gross_margin", {})
        if isinstance(gross_margin, dict) and gross_margin:
            suggestions.append("What explains the gross margin movement?")

        risks = ((qual_result or {}).get("risk_factors") or {})
        if isinstance(risks, dict) and risks.get("key_risks"):
            suggestions.append("Which risk factors does management emphasize most?")

        ceo = ((qual_result or {}).get("ceo_message") or {})
        if isinstance(ceo, dict) and ceo.get("disconnect_detected"):
            suggestions.append("Where does management tone diverge from the underlying numbers?")

        if "cash" not in question.lower():
            suggestions.append("How does operating cash flow compare with reported earnings?")
        if "margin" not in question.lower():
            suggestions.append("What is the margin trend across the latest two fiscal years?")
        if "risk" not in question.lower():
            suggestions.append("What are the key operational and market risks in the report?")
        if "outlook" not in question.lower():
            suggestions.append("What outlook did management give for the next period?")

        deduped = []
        seen = set()
        for suggestion in suggestions:
            if suggestion in seen:
                continue
            seen.add(suggestion)
            deduped.append(suggestion)

        return deduped[:4]

    def _format_history(self, chat_history: List[Dict[str, Any]]) -> str:
        """Format recent chat history for the prompt."""
        if not chat_history:
            return "No prior conversation."

        lines = []
        for message in chat_history[-6:]:
            role = message.get("role", "user").upper()
            content = message.get("content", "")
            lines.append(f"{role}: {content}")
        return "\n".join(lines)

    def _format_hits(self, hits: List[Dict[str, Any]]) -> str:
        """Format retrieved citations into an LLM context block."""
        blocks = []
        for index, hit in enumerate(hits, start=1):
            blocks.append(
                f"[Source {index}] Page {hit['page']} | Section: {hit['section']} | "
                f"Category: {hit['category']}\n{hit['content']}"
            )
        return "\n\n---\n\n".join(blocks)

    def _fallback_sources(self, hits: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Trim retrieval hits into source payloads."""
        sources = []
        for hit in hits[:4]:
            sources.append(
                {
                    "page": hit["page"],
                    "section": hit["section"],
                    "category": hit["category"],
                    "source": hit["source"],
                    "content": hit["content"][:240].strip(),
                }
            )
        return sources

    def _normalize_answer(
        self,
        parsed: Dict[str, Any],
        fallback_sources: List[Dict[str, Any]],
        question: str,
    ) -> Dict[str, Any]:
        """Normalize the model response into the expected shape."""
        answer = str(parsed.get("answer", "")).strip()
        sources = self._normalize_sources(parsed.get("sources"), fallback_sources)
        followups = parsed.get("suggested_followups")
        if not isinstance(followups, list) or not followups:
            followups = self.suggest_followups(question=question)

        return {
            "answer": answer or "I could not generate a grounded answer from the retrieved passages.",
            "sources": sources,
            "suggested_followups": [str(item).strip() for item in followups[:4] if str(item).strip()],
        }

    def _normalize_sources(
        self,
        sources: Optional[List[Dict[str, Any]]],
        fallback_sources: List[Dict[str, Any]],
    ) -> List[Dict[str, Any]]:
        """Normalize source payloads."""
        normalized = []
        for source in sources or []:
            if not isinstance(source, dict):
                continue
            normalized.append(
                {
                    "page": source.get("page", "unknown"),
                    "section": source.get("section", "Report excerpt"),
                    "category": source.get("category", "unknown"),
                    "source": source.get("source", "unknown"),
                    "content": source.get("content", "").strip(),
                }
            )
        return normalized or fallback_sources

    def _fallback_answer(
        self,
        raw: str,
        fallback_sources: List[Dict[str, Any]],
        question: str,
    ) -> Dict[str, Any]:
        """Return a minimally structured answer if JSON parsing fails."""
        answer = raw.strip() if raw.strip() else "I could not produce a structured answer from the model."
        return {
            "answer": answer,
            "sources": fallback_sources,
            "suggested_followups": self.suggest_followups(question=question),
        }
