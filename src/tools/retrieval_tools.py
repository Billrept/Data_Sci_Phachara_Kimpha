"""
RAG retrieval tools for financial and narrative analysis.

Provides string-returning tools for agents and structured source retrieval for chat/citations.
"""
import sys
import types
from typing import Dict, List, Optional

from langchain_core.documents import Document
from langchain_core.tools import Tool

from src.ingestion.vector_store import FinancialVectorStore

_STATE_KEY = "_rag_vector_store_state"
sys.modules.setdefault("src.tools.retrieval_tools", sys.modules[__name__])
sys.modules.setdefault("tools.retrieval_tools", sys.modules[__name__])


def _shared_state():
    """Return a process-wide shared retrieval state across import aliases."""
    state = sys.modules.get(_STATE_KEY)
    if state is None:
        state = types.SimpleNamespace(vector_store=None)
        sys.modules[_STATE_KEY] = state
    return state


def get_vector_store() -> FinancialVectorStore:
    """Get or create the global vector store instance."""
    state = _shared_state()
    if state.vector_store is None:
        state.vector_store = FinancialVectorStore()
    return state.vector_store


def set_vector_store(store: FinancialVectorStore) -> None:
    """Set a custom vector store instance."""
    state = _shared_state()
    state.vector_store = store


def _format_documents(docs: List[Document]) -> str:
    """Format retrieved documents for an LLM prompt."""
    if not docs:
        return "No relevant documents found."

    formatted = []
    for index, doc in enumerate(docs, start=1):
        page = doc.metadata.get("page", "unknown")
        category = doc.metadata.get("category", "unknown")
        source = doc.metadata.get("source") or doc.metadata.get("filename") or "unknown"
        section = doc.metadata.get("section", category)
        formatted.append(
            f"[Document {index}] (Page {page}, Section: {section}, Source: {source})\n"
            f"{doc.page_content}\n"
        )
    return "\n---\n".join(formatted)


def _normalize_hit(
    doc: Document,
    score: float,
    collection: str,
) -> Dict[str, object]:
    """Normalize a document hit into a citation-friendly structure."""
    return {
        "collection": collection,
        "content": doc.page_content,
        "page": doc.metadata.get("page", "unknown"),
        "category": doc.metadata.get("category", "unknown"),
        "section": doc.metadata.get("section", doc.metadata.get("category", "unknown")),
        "source": doc.metadata.get("source") or doc.metadata.get("filename") or "unknown",
        "relevance_score": round(float(score), 4),
        "metadata": dict(doc.metadata),
    }


def search_financial_data(query: str) -> str:
    """Search for financial data including revenue, profit, balance sheet items."""
    store = get_vector_store()
    docs = store.search_financial(query, k=5)
    return _format_documents(docs)


def search_financial_data_with_sources(query: str, k: int = 5) -> List[Dict[str, object]]:
    """Return financial documents with citation metadata."""
    store = get_vector_store()
    return [
        _normalize_hit(doc, score, "financial")
        for doc, score in store.search_financial_with_scores(query, k=k)
    ]


def search_narrative_content(query: str) -> str:
    """Search for narrative content including MD&A, outlook, and risk factors."""
    store = get_vector_store()
    docs = store.search_narrative(query, k=5)
    return _format_documents(docs)


def search_narrative_content_with_sources(query: str, k: int = 5) -> List[Dict[str, object]]:
    """Return narrative documents with citation metadata."""
    store = get_vector_store()
    return [
        _normalize_hit(doc, score, "narrative")
        for doc, score in store.search_narrative_with_scores(query, k=k)
    ]


def search_with_sources(query: str, k: int = 6) -> List[Dict[str, object]]:
    """Search both collections and return merged citation-ready hits."""
    financial_hits = search_financial_data_with_sources(query, k=k)
    narrative_hits = search_narrative_content_with_sources(query, k=k)
    merged = sorted(
        financial_hits + narrative_hits,
        key=lambda hit: hit["relevance_score"],
        reverse=True,
    )
    return merged[:k]


def search_all_content(query: str) -> str:
    """Search across both financial and narrative content."""
    hits = search_with_sources(query, k=6)
    if not hits:
        return "No relevant documents found."

    financial_docs = [
        Document(page_content=hit["content"], metadata=hit["metadata"])
        for hit in hits
        if hit["collection"] == "financial"
    ]
    narrative_docs = [
        Document(page_content=hit["content"], metadata=hit["metadata"])
        for hit in hits
        if hit["collection"] == "narrative"
    ]

    output = "=== FINANCIAL DATA ===\n"
    output += _format_documents(financial_docs)
    output += "\n\n=== NARRATIVE CONTENT ===\n"
    output += _format_documents(narrative_docs)
    return output


financial_search_tool = Tool(
    name="search_financial_data",
    description="""Search for financial data including revenue, profit, balance sheet items.
    Use this tool when you need to find:
    - Revenue figures (current year and previous year)
    - Net profit/loss
    - Total assets/liabilities
    - Debt-to-equity ratio
    - Financial statement data
    - Year-over-year comparisons
    Input should be a specific query about financial metrics.""",
    func=search_financial_data,
)

narrative_search_tool = Tool(
    name="search_narrative_content",
    description="""Search for narrative content including management discussion, outlook, and risk factors.
    Use this tool when you need to find:
    - CEO/Management messages and letters
    - Business outlook and future plans
    - Risk factors and challenges
    - Strategic direction
    - Market opportunities
    - Company sentiment and tone
    Input should be a topic or question about the company's narrative.""",
    func=search_narrative_content,
)

comprehensive_search_tool = Tool(
    name="search_all_content",
    description="""Search across all report content (both financial and narrative).
    Use this for comprehensive searches that need both numbers and context.
    Input should be a broad query about the company.""",
    func=search_all_content,
)

QUANT_TOOLS = [financial_search_tool]
QUAL_TOOLS = [narrative_search_tool]
ALL_TOOLS = [financial_search_tool, narrative_search_tool, comprehensive_search_tool]
