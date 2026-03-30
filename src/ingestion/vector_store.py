"""
Vector store module using ChromaDB plus BM25 for hybrid retrieval.

Collections:
1. financial_data: statements, tables, numeric content
2. narrative_data: MD&A, outlook, risk factors, commentary
"""
from pathlib import Path
import json
import math
import os
import re
import sys
import types
from typing import Dict, List, Optional, Tuple

import chromadb
from chromadb.config import Settings
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_google_genai import GoogleGenerativeAIEmbeddings

try:
    from rank_bm25 import BM25Okapi
except ImportError:
    class BM25Okapi:  # type: ignore[override]
        """Minimal BM25 fallback used when `rank_bm25` is unavailable."""

        def __init__(self, corpus: List[List[str]], k1: float = 1.5, b: float = 0.75):
            self.corpus = corpus
            self.k1 = k1
            self.b = b
            self.doc_len = [len(doc) for doc in corpus]
            self.avgdl = sum(self.doc_len) / max(len(self.doc_len), 1)

            self.doc_freqs: List[Dict[str, int]] = []
            self.idf: Dict[str, float] = {}
            nd: Dict[str, int] = {}

            for doc in corpus:
                frequencies: Dict[str, int] = {}
                for word in doc:
                    frequencies[word] = frequencies.get(word, 0) + 1
                self.doc_freqs.append(frequencies)
                for word in frequencies:
                    nd[word] = nd.get(word, 0) + 1

            total_docs = len(corpus)
            for word, freq in nd.items():
                self.idf[word] = math.log((total_docs - freq + 0.5) / (freq + 0.5) + 1.0)

        def get_scores(self, query_tokens: List[str]) -> List[float]:
            """Return BM25 scores aligned with corpus order."""
            scores = [0.0] * len(self.corpus)
            for index, doc in enumerate(self.corpus):
                doc_length = len(doc)
                frequencies = self.doc_freqs[index]
                for token in query_tokens:
                    if token not in frequencies:
                        continue
                    term_freq = frequencies[token]
                    idf = self.idf.get(token, 0.0)
                    denominator = term_freq + self.k1 * (
                        1.0 - self.b + self.b * doc_length / max(self.avgdl, 1e-9)
                    )
                    scores[index] += idf * (term_freq * (self.k1 + 1.0)) / max(denominator, 1e-9)
            return scores

from src.config import (
    CHROMA_PERSIST_DIR,
    EMBEDDING_MODEL,
    EMBEDDING_PROVIDER,
    GOOGLE_API_KEY,
)

sys.modules.setdefault("src.ingestion.vector_store", sys.modules[__name__])
sys.modules.setdefault("ingestion.vector_store", sys.modules[__name__])

DEFAULT_EMBEDDING_PROVIDER = EMBEDDING_PROVIDER
DEFAULT_EMBEDDING_MODEL = EMBEDDING_MODEL
INDEX_METADATA_FILENAME = ".index_metadata.json"
RRF_K = 60
_EMBEDDING_CACHE_STATE_KEY = "_rag_embedding_cache_state"


def _embedding_cache() -> Dict[Tuple[str, str], object]:
    """Return a process-wide embedding instance cache shared across import aliases."""
    state = sys.modules.get(_EMBEDDING_CACHE_STATE_KEY)
    if state is None:
        state = types.SimpleNamespace(cache={})
        sys.modules[_EMBEDDING_CACHE_STATE_KEY] = state
    return state.cache


_EMBEDDING_INSTANCE_CACHE = _embedding_cache()


class LocalQwenEmbeddings:
    """Local Hugging Face embeddings wrapper for Qwen embedding models."""

    def __init__(
        self,
        model_name: str,
        *,
        max_length: int = 1024,
        batch_size: int = 8,
        device: Optional[str] = None,
    ):
        try:
            import torch
            from transformers import AutoModel, AutoTokenizer
        except ImportError as exc:
            raise RuntimeError(
                "Local HuggingFace embeddings require `torch` and `transformers` in the active virtualenv."
            ) from exc

        self._torch = torch
        self._batch_size = batch_size
        self._max_length = max_length

        mps_backend = getattr(torch.backends, "mps", None)
        if device:
            resolved_device = device
        elif mps_backend and mps_backend.is_available():
            resolved_device = "mps"
        elif torch.cuda.is_available():
            resolved_device = "cuda"
        else:
            resolved_device = "cpu"
        self._device = resolved_device

        self._tokenizer = AutoTokenizer.from_pretrained(
            model_name,
            trust_remote_code=True,
            token=(os.getenv("HF_TOKEN") or os.getenv("HUGGINGFACE_HUB_TOKEN")),
        )
        self._model = AutoModel.from_pretrained(
            model_name,
            trust_remote_code=True,
            token=(os.getenv("HF_TOKEN") or os.getenv("HUGGINGFACE_HUB_TOKEN")),
        ).to(self._device)
        self._model.eval()

    def _mean_pool(self, last_hidden_state, attention_mask):
        mask = attention_mask.unsqueeze(-1).to(last_hidden_state.dtype)
        masked_hidden = last_hidden_state * mask
        token_count = mask.sum(dim=1).clamp(min=1e-9)
        return masked_hidden.sum(dim=1) / token_count

    def _encode_batch(self, texts: List[str]) -> List[List[float]]:
        inputs = self._tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=self._max_length,
            return_tensors="pt",
        )
        inputs = {key: value.to(self._device) for key, value in inputs.items()}

        with self._torch.inference_mode():
            outputs = self._model(**inputs)
            embeddings = self._mean_pool(outputs.last_hidden_state, inputs["attention_mask"])
            embeddings = self._torch.nn.functional.normalize(embeddings, p=2, dim=1)

        return embeddings.detach().cpu().tolist()

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        vectors: List[List[float]] = []
        for index in range(0, len(texts), self._batch_size):
            chunk = texts[index : index + self._batch_size]
            if not chunk:
                continue
            vectors.extend(self._encode_batch(chunk))
        return vectors

    def embed_query(self, text: str) -> List[float]:
        return self._encode_batch([text])[0]


def create_embeddings(
    embedding_provider: Optional[str] = None,
    embedding_model: Optional[str] = None,
    google_api_key: Optional[str] = None,
):
    """Create the configured embedding backend."""
    provider = (embedding_provider or DEFAULT_EMBEDDING_PROVIDER).lower()
    model_name = embedding_model or DEFAULT_EMBEDDING_MODEL
    cache_key = (provider, model_name)
    if cache_key in _EMBEDDING_INSTANCE_CACHE:
        return _EMBEDDING_INSTANCE_CACHE[cache_key]

    if provider == "gemini":
        api_key = google_api_key or GOOGLE_API_KEY
        if not api_key:
            raise ValueError("GOOGLE_API_KEY not set")
        embedding = GoogleGenerativeAIEmbeddings(
            model=model_name,
            google_api_key=api_key,
        )
        _EMBEDDING_INSTANCE_CACHE[cache_key] = embedding
        return embedding

    if provider in {"huggingface", "hf", "local"}:
        embedding = LocalQwenEmbeddings(model_name=model_name)
        _EMBEDDING_INSTANCE_CACHE[cache_key] = embedding
        return embedding

    raise ValueError(f"Unsupported embedding provider: {provider}")


class FinancialVectorStore:
    """
    Dual-collection store for financial report analysis with hybrid retrieval.

    Financial queries use reciprocal-rank fusion across vector search and BM25.
    Narrative queries remain vector-only because semantic similarity performs better.
    """

    def __init__(
        self,
        persist_directory: Optional[str] = None,
        embedding_provider: Optional[str] = None,
        embedding_model: Optional[str] = None,
        embeddings=None,
        load_embeddings: bool = True,
    ):
        self.persist_dir = persist_directory or CHROMA_PERSIST_DIR
        self.persist_path = Path(self.persist_dir)
        self.embedding_provider_name = (embedding_provider or DEFAULT_EMBEDDING_PROVIDER).lower()
        self.embedding_model_name = embedding_model or DEFAULT_EMBEDDING_MODEL
        self._load_embeddings = load_embeddings

        if embeddings is None:
            self.embeddings = None
            if load_embeddings:
                self._ensure_embeddings()
        else:
            self.embeddings = embeddings

        self.client = chromadb.PersistentClient(
            path=self.persist_dir,
            settings=Settings(anonymized_telemetry=False),
        )

        self._financial_store: Optional[Chroma] = None
        self._narrative_store: Optional[Chroma] = None
        self._bm25_indexes: Dict[str, Optional[BM25Okapi]] = {
            "financial_data": None,
            "narrative_data": None,
        }
        self._bm25_documents: Dict[str, List[Document]] = {
            "financial_data": [],
            "narrative_data": [],
        }

    @property
    def financial_store(self) -> Chroma:
        """Get or create the financial data vector store."""
        if self._financial_store is None:
            self._financial_store = Chroma(
                client=self.client,
                collection_name="financial_data",
                embedding_function=self.embeddings,
            )
        return self._financial_store

    @property
    def narrative_store(self) -> Chroma:
        """Get or create the narrative data vector store."""
        if self._narrative_store is None:
            self._narrative_store = Chroma(
                client=self.client,
                collection_name="narrative_data",
                embedding_function=self.embeddings,
            )
        return self._narrative_store

    def add_financial_documents(self, documents: List[Document]) -> None:
        """Add financial documents to the financial collection."""
        if not documents:
            return
        self._ensure_index_ready()
        self.financial_store.add_documents(documents)
        self._refresh_bm25_index("financial_data")
        self._write_index_metadata()
        print(f"Added {len(documents)} financial documents to vector store")

    def add_narrative_documents(self, documents: List[Document]) -> None:
        """Add narrative documents to the narrative collection."""
        if not documents:
            return
        self._ensure_index_ready()
        self.narrative_store.add_documents(documents)
        self._refresh_bm25_index("narrative_data")
        self._write_index_metadata()
        print(f"Added {len(documents)} narrative documents to vector store")

    def search_financial(self, query: str, k: int = 5) -> List[Document]:
        """Search the financial collection with hybrid retrieval."""
        return [doc for doc, _ in self.search_financial_with_scores(query, k=k)]

    def search_financial_with_scores(self, query: str, k: int = 5) -> List[Tuple[Document, float]]:
        """Search the financial collection and return hybrid scores."""
        return self.hybrid_search(query, k=k)

    def search_narrative(self, query: str, k: int = 5) -> List[Document]:
        """Search the narrative collection with vector search."""
        return [doc for doc, _ in self.search_narrative_with_scores(query, k=k)]

    def search_narrative_with_scores(self, query: str, k: int = 5) -> List[Tuple[Document, float]]:
        """Search the narrative collection and return similarity-derived scores."""
        self._ensure_index_ready()
        results = self.narrative_store.similarity_search_with_score(query, k=k)
        scored_results: List[Tuple[Document, float]] = []

        for rank, (doc, distance) in enumerate(results, start=1):
            score = max(0.0, 1.0 / (1.0 + float(distance)))
            score += 1.0 / (RRF_K + rank)
            scored_results.append((doc, score))

        return scored_results

    def search_all(self, query: str, k: int = 3) -> dict:
        """Search both collections and return combined results."""
        return {
            "financial": self.search_financial(query, k=k),
            "narrative": self.search_narrative(query, k=k),
        }

    def hybrid_search(
        self,
        query: str,
        k: int = 5,
        vector_k: int = 20,
        bm25_k: int = 20,
    ) -> List[Tuple[Document, float]]:
        """Fuse vector and BM25 ranks for financial retrieval."""
        self._ensure_index_ready()
        vector_results = self.financial_store.similarity_search_with_score(query, k=vector_k)
        bm25_results = self._bm25_search("financial_data", query, k=bm25_k)

        fused: Dict[str, Dict[str, object]] = {}

        for rank, (doc, distance) in enumerate(vector_results, start=1):
            key = self._document_key(doc)
            entry = fused.setdefault(key, {"doc": doc, "score": 0.0})
            entry["score"] += 1.0 / (RRF_K + rank)
            entry["score"] += max(0.0, 1.0 / (1.0 + float(distance))) * 0.05

        for rank, (doc, bm25_score) in enumerate(bm25_results, start=1):
            key = self._document_key(doc)
            entry = fused.setdefault(key, {"doc": doc, "score": 0.0})
            entry["score"] += 1.0 / (RRF_K + rank)
            entry["score"] += float(max(bm25_score, 0.0)) * 0.0005

        ranked = sorted(
            ((entry["doc"], float(entry["score"])) for entry in fused.values()),
            key=lambda item: item[1],
            reverse=True,
        )
        return ranked[:k]

    def clear_all(self) -> None:
        """Clear all collections and reset embedding metadata."""
        for collection_name in ("financial_data", "narrative_data"):
            try:
                self.client.delete_collection(collection_name)
            except Exception:
                pass
            self._bm25_indexes[collection_name] = None
            self._bm25_documents[collection_name] = []

        self._financial_store = None
        self._narrative_store = None

        metadata_path = self._index_metadata_path()
        if metadata_path.exists():
            metadata_path.unlink()

        print("All collections cleared")

    def get_stats(self) -> dict:
        """Get statistics about the vector store."""
        index_compatible, index_message = self._index_compatibility()
        return {
            "financial_count": self.financial_store._collection.count(),
            "narrative_count": self.narrative_store._collection.count(),
            "persist_directory": self.persist_dir,
            "embedding_provider": self.embedding_provider_name,
            "embedding_model": self.embedding_model_name,
            "index_compatible": index_compatible,
            "index_message": index_message,
        }

    def has_data(self) -> bool:
        """Check if vector store has any indexed data."""
        try:
            return self._has_persisted_documents()
        except Exception:
            return False

    def get_metadata(self) -> dict:
        """Get metadata about indexed documents."""
        index_compatible, index_message = self._index_compatibility()

        try:
            fin_col = self.financial_store._collection
            nar_col = self.narrative_store._collection

            source = "Unknown"
            try:
                fin_peek = fin_col.peek(1)
                if fin_peek and fin_peek.get("metadatas"):
                    meta = fin_peek["metadatas"][0]
                    source = meta.get("source", meta.get("filename", "Unknown"))
            except Exception:
                pass

            return {
                "financial_docs": fin_col.count(),
                "narrative_docs": nar_col.count(),
                "source": source,
                "persist_dir": self.persist_dir,
                "embedding_provider": self.embedding_provider_name,
                "embedding_model": self.embedding_model_name,
                "index_compatible": index_compatible,
                "index_message": index_message,
            }
        except Exception:
            return {
                "financial_docs": 0,
                "narrative_docs": 0,
                "source": "None",
                "embedding_provider": self.embedding_provider_name,
                "embedding_model": self.embedding_model_name,
                "index_compatible": index_compatible,
                "index_message": index_message,
            }

    def _refresh_bm25_index(self, collection_name: str) -> None:
        """Rebuild a BM25 index from persisted collection contents."""
        documents = self._load_collection_documents(collection_name)
        self._bm25_documents[collection_name] = documents

        if not documents:
            self._bm25_indexes[collection_name] = None
            return

        tokenized_corpus = [self._tokenize(doc.page_content) or [""] for doc in documents]
        self._bm25_indexes[collection_name] = BM25Okapi(tokenized_corpus)

    def _ensure_bm25_index(self, collection_name: str) -> None:
        """Lazy-load the BM25 index from Chroma when needed."""
        if self._bm25_indexes[collection_name] is None:
            self._refresh_bm25_index(collection_name)

    def _bm25_search(self, collection_name: str, query: str, k: int = 5) -> List[Tuple[Document, float]]:
        """Run BM25 against a collection."""
        self._ensure_bm25_index(collection_name)
        bm25 = self._bm25_indexes.get(collection_name)
        documents = self._bm25_documents.get(collection_name, [])

        if not bm25 or not documents:
            return []

        tokens = self._tokenize(query)
        if not tokens:
            return []

        scores = bm25.get_scores(tokens)
        ranked_indexes = sorted(
            range(len(scores)),
            key=lambda idx: scores[idx],
            reverse=True,
        )

        results: List[Tuple[Document, float]] = []
        for idx in ranked_indexes[:k]:
            if scores[idx] <= 0:
                continue
            results.append((documents[idx], float(scores[idx])))
        return results

    def _load_collection_documents(self, collection_name: str) -> List[Document]:
        """Load persisted documents from a Chroma collection."""
        collection = self._get_collection(collection_name)
        data = collection.get(include=["documents", "metadatas"])
        texts = data.get("documents") or []
        metadatas = data.get("metadatas") or []

        documents: List[Document] = []
        for index, text in enumerate(texts):
            metadata = metadatas[index] if index < len(metadatas) else {}
            documents.append(Document(page_content=text or "", metadata=metadata or {}))
        return documents

    def _get_collection(self, collection_name: str):
        """Resolve a collection from the corresponding store."""
        if collection_name == "financial_data":
            return self.financial_store._collection
        if collection_name == "narrative_data":
            return self.narrative_store._collection
        raise ValueError(f"Unknown collection: {collection_name}")

    def _document_key(self, doc: Document) -> str:
        """Build a stable dedupe key for fused retrieval."""
        page = doc.metadata.get("page", "unknown")
        category = doc.metadata.get("category", "unknown")
        prefix = doc.page_content[:160]
        return f"{page}:{category}:{prefix}"

    def _tokenize(self, text: str) -> List[str]:
        """Tokenize text for BM25 while preserving numbers and Thai words."""
        return re.findall(r"[\w%./,-]+", text.lower())

    def _ensure_index_ready(self) -> None:
        """Ensure embeddings are loaded and the persisted index matches the config."""
        compatible, message = self._index_compatibility()
        if not compatible:
            raise ValueError(message)
        self._ensure_embeddings()

    def _ensure_embeddings(self) -> None:
        """Lazy-load embeddings only when vector operations need them."""
        if self.embeddings is not None:
            return

        cache_key = (self.embedding_provider_name, self.embedding_model_name)
        if cache_key in _EMBEDDING_INSTANCE_CACHE:
            print(
                "Reusing embeddings: "
                f"{self.embedding_provider_name}/{self.embedding_model_name}"
            )
        else:
            print(
                "Loading embeddings: "
                f"{self.embedding_provider_name}/{self.embedding_model_name}"
            )
        self.embeddings = create_embeddings(
            embedding_provider=self.embedding_provider_name,
            embedding_model=self.embedding_model_name,
        )
        self._financial_store = None
        self._narrative_store = None

    def _index_metadata_path(self) -> Path:
        """Return the metadata sidecar path for the persisted index."""
        return self.persist_path / INDEX_METADATA_FILENAME

    def _expected_index_metadata(self) -> dict:
        """Return the embedding metadata expected by the current runtime."""
        return {
            "embedding_provider": self.embedding_provider_name,
            "embedding_model": self.embedding_model_name,
        }

    def _read_index_metadata(self) -> Optional[dict]:
        """Read the persisted embedding metadata if present."""
        metadata_path = self._index_metadata_path()
        if not metadata_path.exists():
            return None

        try:
            return json.loads(metadata_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return None

    def _write_index_metadata(self) -> None:
        """Persist embedding metadata after a successful re-index."""
        self.persist_path.mkdir(parents=True, exist_ok=True)
        metadata_path = self._index_metadata_path()
        metadata_path.write_text(
            json.dumps(self._expected_index_metadata(), indent=2),
            encoding="utf-8",
        )

    def _has_persisted_documents(self) -> bool:
        """Check whether either collection currently has persisted documents."""
        fin_count = self.financial_store._collection.count()
        nar_count = self.narrative_store._collection.count()
        return (fin_count + nar_count) > 0

    def _index_compatibility(self) -> Tuple[bool, Optional[str]]:
        """Validate that the persisted index matches the current embedding config."""
        try:
            has_documents = self._has_persisted_documents()
        except Exception:
            return True, None

        if not has_documents:
            return True, None

        stored_metadata = self._read_index_metadata()
        expected_metadata = self._expected_index_metadata()

        if stored_metadata is None:
            return (
                False,
                "The existing Chroma index predates the current embedding metadata format. "
                "Clear the index and re-ingest the report before loading it.",
            )

        if stored_metadata != expected_metadata:
            stored_provider = stored_metadata.get("embedding_provider", "unknown")
            stored_model = stored_metadata.get("embedding_model", "unknown")
            return (
                False,
                "The existing Chroma index was built with "
                f"{stored_provider}/{stored_model}, but the app is configured for "
                f"{expected_metadata['embedding_provider']}/{expected_metadata['embedding_model']}. "
                "Clear the index and re-ingest the report.",
            )

        return True, None


def create_retriever(vector_store: FinancialVectorStore, collection_type: str, k: int = 5):
    """Create a retriever for use with LangChain agents."""
    if collection_type == "financial":
        return vector_store.financial_store.as_retriever(search_kwargs={"k": k})
    if collection_type == "narrative":
        return vector_store.narrative_store.as_retriever(search_kwargs={"k": k})
    raise ValueError(f"Unknown collection type: {collection_type}")


if __name__ == "__main__":
    store = FinancialVectorStore()
    print("Vector Store Stats:", store.get_stats())
