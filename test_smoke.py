"""Smoke tests for the upgraded RAG stack."""
import importlib
import tempfile

from langchain_core.documents import Document
from langchain_core.messages import HumanMessage, SystemMessage

from src.agents.chat_agent import ChatAgent
from src.agents import qual_agent as qual_agent_module
from src.agents import judge_agent as judge_agent_module
from src.config import (
    EMBEDDING_MODEL,
    EMBEDDING_PROVIDER,
    TURBOQUANT_MAX_TOKENS,
    TURBOQUANT_MODEL,
)
from src.ingestion import vector_store as vector_store_module
from src.ingestion.vector_store import FinancialVectorStore, create_embeddings
from src import llm_provider as llm_provider_module
from src.llm_provider import TurboQuantChatModel, append_no_think, build_turboquant_prompt_cache


class DummyEmbeddings:
    """Deterministic embeddings for lightweight retrieval tests."""

    def embed_documents(self, texts):
        return [self._embed(text) for text in texts]

    def embed_query(self, text):
        return self._embed(text)

    def _embed(self, text):
        length = float(len(text))
        ascii_sum = float(sum(ord(char) for char in text[:32]))
        digit_count = float(sum(char.isdigit() for char in text))
        return [length, ascii_sum, digit_count]


class StubResponse:
    def __init__(self, content):
        self.content = content


class StubLLM:
    """Minimal LLM stub that returns deterministic JSON."""

    def invoke(self, messages):
        assert messages[-1].content.endswith("/no_think")
        return StubResponse(
            """
            {
              "answer": "Gross margin declined according to the report (p.73). Interpretation: margin pressure likely came from cost inflation.",
              "sources": [
                {
                  "page": 73,
                  "section": "Statement of Comprehensive Income",
                  "category": "financial",
                  "source": "sample.pdf",
                  "content": "Gross margin fell from 24.1% to 22.8%."
                }
              ],
              "suggested_followups": [
                "What drove the margin decline?",
                "How did operating cash flow trend?",
                "What risks did management mention?"
              ]
            }
            """
        )


class FakeTurboQuantRuntime:
    """Test double for the MLX runtime adapter."""

    def __init__(self):
        self.messages = None
        self.prompt_tokens = None

    def tokenize_messages(self, messages):
        self.messages = list(messages)
        return [101, 102, 103]

    def generate(self, prompt_tokens, *, max_tokens, temperature):
        self.prompt_tokens = list(prompt_tokens)
        assert max_tokens > 0
        assert temperature >= 0.0
        return '{"answer":"ok"}'


def test_config_defaults():
    assert EMBEDDING_PROVIDER == "huggingface"
    assert EMBEDDING_MODEL == "Qwen/Qwen3-Embedding-0.6B"
    assert TURBOQUANT_MODEL == "mlx-community/Qwen3.5-9B-OptiQ-4bit"
    assert TURBOQUANT_MAX_TOKENS >= 256


def test_append_no_think_provider_aware():
    messages = [
        SystemMessage(content="system"),
        HumanMessage(content="Summarize the report."),
    ]

    turboquant_messages = append_no_think(
        messages,
        provider="turboquant",
        model_name="mlx-community/Qwen3.5-9B-OptiQ-4bit",
    )
    assert turboquant_messages[-1].content.endswith("/no_think")

    gemini_messages = append_no_think(messages, provider="gemini", model_name="gemini-2.0-flash")
    assert gemini_messages[-1].content == "Summarize the report."


def test_huggingface_qwen_embeddings_backend():
    class FakeLocalQwenEmbeddings:
        def __init__(self, model_name: str):
            self.model_name = model_name

    original_cls = vector_store_module.LocalQwenEmbeddings
    vector_store_module.LocalQwenEmbeddings = FakeLocalQwenEmbeddings

    try:
        embeddings = create_embeddings(
            embedding_provider="huggingface",
            embedding_model="Qwen/Qwen3-Embedding-0.6B",
        )
    finally:
        vector_store_module.LocalQwenEmbeddings = original_cls

    assert isinstance(embeddings, FakeLocalQwenEmbeddings)
    assert embeddings.model_name == "Qwen/Qwen3-Embedding-0.6B"


def test_embedding_cache_shared_across_aliases():
    plain_module = importlib.import_module("ingestion.vector_store")
    calls = {"count": 0}

    class FakeLocalQwenEmbeddings:
        def __init__(self, model_name: str):
            calls["count"] += 1
            self.model_name = model_name

    original_src_cls = vector_store_module.LocalQwenEmbeddings
    original_plain_cls = plain_module.LocalQwenEmbeddings
    vector_store_module._EMBEDDING_INSTANCE_CACHE.clear()
    try:
        vector_store_module.LocalQwenEmbeddings = FakeLocalQwenEmbeddings
        plain_module.LocalQwenEmbeddings = FakeLocalQwenEmbeddings
        first = vector_store_module.create_embeddings(
            embedding_provider="huggingface",
            embedding_model="Qwen/Qwen3-Embedding-0.6B",
        )
        second = plain_module.create_embeddings(
            embedding_provider="huggingface",
            embedding_model="Qwen/Qwen3-Embedding-0.6B",
        )
    finally:
        vector_store_module.LocalQwenEmbeddings = original_src_cls
        plain_module.LocalQwenEmbeddings = original_plain_cls

    assert calls["count"] == 1
    assert first is second


def test_turboquant_cache_builder_only_replaces_self_attention_layers():
    class FakeAttention:
        head_dim = 128

    class AttentionLayer:
        def __init__(self):
            self.self_attn = FakeAttention()

    class MlpOnlyLayer:
        pass

    class FakeModel:
        def __init__(self):
            self.layers = [AttentionLayer(), MlpOnlyLayer(), AttentionLayer()]

        def make_cache(self):
            return ["keep-0", "keep-1", "keep-2"]

    def fake_cache_factory(**kwargs):
        return {"replacement": True, **kwargs}

    caches = build_turboquant_prompt_cache(
        FakeModel(),
        bits=4,
        group_size=64,
        variant="v2_rotated",
        cache_factory=fake_cache_factory,
    )

    assert caches[0]["replacement"] is True
    assert caches[0]["head_dim"] == 128
    assert caches[1] == "keep-1"
    assert caches[2]["group_size"] == 64


def test_bm25_hybrid_search():
    with tempfile.TemporaryDirectory() as tempdir:
        store = FinancialVectorStore(
            persist_directory=tempdir,
            embeddings=DummyEmbeddings(),
        )
        store.add_financial_documents(
            [
                Document(
                    page_content="Gross margin declined to 22.8% in 2024 due to higher raw material costs.",
                    metadata={"page": 73, "category": "financial", "section": "Statement of Comprehensive Income"},
                ),
                Document(
                    page_content="Revenue increased 15% year over year to 146,371 M THB.",
                    metadata={"page": 74, "category": "financial", "section": "Statement of Comprehensive Income"},
                ),
            ]
        )
        results = store.search_financial_with_scores("gross margin 2024", k=2)
        assert results
        assert results[0][0].metadata["page"] == 73


def test_chat_agent_shape():
    agent = ChatAgent(
        llm=StubLLM(),
        retriever=lambda query, k=6: [
            {
                "page": 73,
                "section": "Statement of Comprehensive Income",
                "category": "financial",
                "source": "sample.pdf",
                "content": "Gross margin fell from 24.1% to 22.8%.",
                "relevance_score": 1.0,
            }
        ],
    )
    result = agent.ask("What happened to gross margin?", chat_history=[])
    assert {"answer", "sources", "suggested_followups"} <= set(result.keys())
    assert result["sources"][0]["page"] == 73
    assert result["suggested_followups"]


def test_qual_agent_json_repair_path():
    class FakeLLM:
        def __init__(self):
            self.calls = 0

        def invoke(self, messages):
            self.calls += 1
            if self.calls == 1:
                return StubResponse("Thinking Process:\n- analyze inputs first")
            return StubResponse(
                """
                {
                  "overall_sentiment": "MIXED",
                  "confidence_score": 0.6,
                  "corporate_speak_detected": false,
                  "thai_patterns_detected": [],
                  "ceo_message": {"tone": "neutral", "source_quotes": []},
                  "business_outlook": {"sentiment": "MIXED", "source_quotes": []},
                  "risk_factors": {"severity": "MEDIUM", "source_quotes": []},
                  "source_quotes": []
                }
                """
            )

    fake_hits = [
        {
            "page": 3,
            "section": "Management Message",
            "category": "narrative",
            "content": "Management discussion references outlook and risk factors.",
            "source": "sample.pdf",
            "relevance_score": 1.0,
        }
    ]
    original_search = qual_agent_module.search_narrative_content_with_sources
    qual_agent_module.search_narrative_content_with_sources = lambda query, k=4: fake_hits
    try:
        agent = qual_agent_module.QualAgent(llm=FakeLLM())
        result = agent.analyze()
    finally:
        qual_agent_module.search_narrative_content_with_sources = original_search

    assert result.get("error") is None
    assert result["overall_sentiment"] == "MIXED"


def test_judge_agent_json_repair_path():
    class FakeLLM:
        def __init__(self):
            self.calls = 0

        def invoke(self, messages):
            self.calls += 1
            if self.calls == 1:
                return StubResponse("Thinking Process:\n- weigh quant/qual")
            return StubResponse(
                """
                {
                  "final_signal": "MIXED",
                  "signal_emoji": "🟡",
                  "confidence": "medium",
                  "trend_classification": "stable",
                  "accrual_quality_check": {"status": "watch", "note": "OCF trails earnings."},
                  "consistency_check": {"is_aligned": true, "discrepancy_notes": ""},
                  "key_findings": {"positives": [], "negatives": [], "watch_items": []},
                  "recommendation": "Monitor cash conversion closely.",
                  "summary": "Mixed signal with cash-flow watch item."
                }
                """
            )

    agent = judge_agent_module.JudgeAgent(llm=FakeLLM())
    result = agent.analyze(
        {
            "overall_financial_health": "mixed",
            "trend_classification": "stable",
            "accrual_quality": {"assessment": "watch", "note": "OCF trails earnings."},
        },
        {"overall_sentiment": "mixed"},
    )

    assert result.get("error") is None
    assert result["final_signal"] == "MIXED"


def test_turboquant_chat_adapter_shape():
    runtime = FakeTurboQuantRuntime()
    llm = TurboQuantChatModel(runtime=runtime)
    response = llm.invoke(
        [
            SystemMessage(content="system"),
            HumanMessage(content="Summarize the report."),
        ]
    )

    assert response.content == '{"answer":"ok"}'
    assert runtime.prompt_tokens == [101, 102, 103]
    assert runtime.messages[-1].content.endswith("/no_think")


def test_qwen_chat_template_disables_thinking():
    captured = {}

    class FakeTokenizer:
        chat_template = "{{ messages }}"

        def apply_chat_template(self, messages, **kwargs):
            captured["messages"] = messages
            captured["kwargs"] = kwargs
            return [101, 102]

    class FakeMX:
        @staticmethod
        def array(values):
            return values

    runtime = llm_provider_module._TurboQuantMLXRuntime.__new__(llm_provider_module._TurboQuantMLXRuntime)
    runtime.model_name = "mlx-community/Qwen3.5-9B-OptiQ-4bit"
    runtime.tokenizer = FakeTokenizer()
    runtime.mx = FakeMX()

    prompt = runtime.tokenize_messages(
        [
            SystemMessage(content="JSON only"),
            HumanMessage(content="Return the answer"),
        ]
    )

    assert prompt == [101, 102]
    assert captured["kwargs"]["add_generation_prompt"] is True
    assert captured["kwargs"]["enable_thinking"] is False


if __name__ == "__main__":
    tests = [
        ("config defaults", test_config_defaults),
        ("append no_think provider aware", test_append_no_think_provider_aware),
        ("huggingface qwen embeddings backend", test_huggingface_qwen_embeddings_backend),
        ("embedding cache alias sharing", test_embedding_cache_shared_across_aliases),
        ("turboquant cache builder", test_turboquant_cache_builder_only_replaces_self_attention_layers),
        ("bm25 hybrid search", test_bm25_hybrid_search),
        ("chat agent shape", test_chat_agent_shape),
        ("qual agent json repair path", test_qual_agent_json_repair_path),
        ("judge agent json repair path", test_judge_agent_json_repair_path),
        ("turboquant chat adapter shape", test_turboquant_chat_adapter_shape),
        ("qwen chat template disables thinking", test_qwen_chat_template_disables_thinking),
    ]

    failures = []
    for label, test in tests:
        print(f"Running {label}...")
        try:
            test()
            print(f"PASS: {label}")
        except Exception as exc:
            failures.append((label, exc))
            print(f"FAIL: {label} -> {exc}")

    if failures:
        print("\nSmoke test failures:")
        for label, exc in failures:
            print(f"- {label}: {exc}")
        raise SystemExit(1)

    print("All smoke tests passed.")
