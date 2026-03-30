"""LLM provider module supporting TurboQuant MLX and Gemini."""
from dataclasses import dataclass
from pathlib import Path
import platform
import re
import sys
from threading import Lock
from typing import Any, Iterable, List, Optional, Sequence

from langchain_core.messages import HumanMessage

PROJECT_ROOT = Path(__file__).resolve().parents[1]

from src.config import (
    GEMINI_MODEL,
    GOOGLE_API_KEY,
    LLM_PROVIDER,
    TURBOQUANT_BITS,
    TURBOQUANT_GROUP_SIZE,
    TURBOQUANT_MAX_TOKENS,
    TURBOQUANT_MODEL,
    TURBOQUANT_VARIANT,
)

sys.modules.setdefault("src.llm_provider", sys.modules[__name__])
sys.modules.setdefault("llm_provider", sys.modules[__name__])


@dataclass
class SimpleChatResponse:
    """Minimal response object compatible with the agents' expectations."""

    content: str


def clean_llm_response(response) -> str:
    """Extract and clean content from an LLM response."""
    if hasattr(response, "content"):
        content = response.content
        if isinstance(content, list):
            content = str(content[0]) if content else ""
    else:
        content = str(response)

    content = str(content)
    content = re.sub(r"<think>[\s\S]*?</think>", "", content)
    content = re.sub(r"</?think>", "", content)
    content = re.sub(r"\n{3,}", "\n\n", content)
    return content.strip()


def supports_no_think(
    provider: Optional[str] = None,
    model_name: Optional[str] = None,
) -> bool:
    """Return whether the current provider/model should receive /no_think."""
    selected_provider = (provider or LLM_PROVIDER).lower()
    if selected_provider != "turboquant":
        return False

    selected_model = model_name or TURBOQUANT_MODEL
    return "qwen" in selected_model.lower()


def append_no_think(
    messages: Iterable,
    provider: Optional[str] = None,
    model_name: Optional[str] = None,
) -> List:
    """
    Append /no_think to the last human message for TurboQuant/Qwen direct-answer mode.

    The helper is intentionally safe to call repeatedly and is a no-op for Gemini.
    """
    updated = list(messages)
    if not supports_no_think(provider=provider, model_name=model_name):
        return updated

    for index in range(len(updated) - 1, -1, -1):
        message = updated[index]
        if getattr(message, "type", "") != "human":
            continue

        content = message.content if isinstance(message.content, str) else str(message.content)
        if content.rstrip().endswith("/no_think"):
            return updated

        updated[index] = HumanMessage(
            content=(
                f"{content.rstrip()}\n"
                "Respond with only the final answer.\n"
                "/no_think"
            ),
            additional_kwargs=getattr(message, "additional_kwargs", {}),
            name=getattr(message, "name", None),
        )
        break

    return updated


def _message_to_text(content: Any) -> str:
    """Normalize message content to plain text."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: List[str] = []
        for item in content:
            if isinstance(item, dict) and item.get("type") == "text":
                parts.append(str(item.get("text", "")))
            else:
                parts.append(str(item))
        return "\n".join(part for part in parts if part).strip()
    return str(content)


def _langchain_messages_to_chat(messages: Sequence[Any]) -> List[dict]:
    """Convert LangChain-style messages into chat-template payloads."""
    role_map = {
        "human": "user",
        "ai": "assistant",
        "system": "system",
    }
    chat_messages: List[dict] = []

    for message in messages:
        role = role_map.get(getattr(message, "type", ""), "user")
        chat_messages.append(
            {
                "role": role,
                "content": _message_to_text(getattr(message, "content", "")),
            }
        )

    return chat_messages


def _resolve_transformer_layers(model: Any, expected_layers: int) -> List[Any]:
    """Find the transformer block list on an mlx-lm model."""
    candidates = [
        getattr(model, "layers", None),
        getattr(getattr(model, "model", None), "layers", None),
        getattr(getattr(model, "language_model", None), "layers", None),
    ]

    for candidate in candidates:
        if candidate is None:
            continue
        layers = list(candidate)
        if expected_layers and len(layers) != expected_layers:
            continue
        return layers

    if expected_layers == 0:
        return []

    raise ValueError("Unable to resolve transformer layers for the TurboQuant cache.")


def _resolve_attention_head_dim(attention_module: Any) -> int:
    """Infer the KV head dimension for a transformer attention module."""
    for attr in ("head_dim", "rope_head_dim"):
        value = getattr(attention_module, attr, None)
        if isinstance(value, int) and value > 0:
            return value

    n_kv_heads = (
        getattr(attention_module, "n_kv_heads", None)
        or getattr(attention_module, "num_key_value_heads", None)
    )
    k_proj = getattr(attention_module, "k_proj", None)
    out_features = getattr(k_proj, "out_features", None)

    if out_features is None:
        weight = getattr(k_proj, "weight", None)
        shape = getattr(weight, "shape", None)
        if shape:
            out_features = int(shape[0])

    if isinstance(out_features, int) and isinstance(n_kv_heads, int) and n_kv_heads > 0:
        return out_features // n_kv_heads

    raise ValueError("Unable to infer attention head_dim for TurboQuant cache setup.")


def _default_turboquant_cache_factory(**kwargs):
    """Import the vendored TurboQuant cache lazily."""
    from third_party.turboquant_mlx.cache import TurboQuantKVCacheV2

    return TurboQuantKVCacheV2(**kwargs)


def build_turboquant_prompt_cache(
    model: Any,
    *,
    bits: int = TURBOQUANT_BITS,
    group_size: int = TURBOQUANT_GROUP_SIZE,
    variant: str = TURBOQUANT_VARIANT,
    cache_factory=None,
) -> List[Any]:
    """
    Build a prompt cache that only replaces self-attention layers.

    Qwen3.5 uses hybrid attention, so non-attention cache entries must remain untouched.
    """
    if variant.lower() != "v2_rotated":
        raise ValueError(f"Unsupported TurboQuant variant: {variant}")

    base_cache = list(model.make_cache())
    layers = _resolve_transformer_layers(model, len(base_cache))
    cache_factory = cache_factory or _default_turboquant_cache_factory

    for index, layer in enumerate(layers):
        attention_module = getattr(layer, "self_attn", None)
        if attention_module is None:
            continue

        head_dim = _resolve_attention_head_dim(attention_module)
        base_cache[index] = cache_factory(
            head_dim=head_dim,
            bits=bits,
            group_size=group_size,
            use_qjl=False,
            use_rotation=True,
            use_normalization=True,
        )

    return base_cache


class _TurboQuantMLXRuntime:
    """Lazy-loaded MLX runtime wrapper for TurboQuant inference."""

    def __init__(
        self,
        model_name: str,
        bits: int,
        group_size: int,
        variant: str,
    ):
        self.model_name = model_name
        self.bits = bits
        self.group_size = group_size
        self.variant = variant

        if platform.system() != "Darwin" or platform.machine() != "arm64":
            raise RuntimeError("TurboQuant is supported only on Apple Silicon (Darwin arm64).")

        vendored_path = PROJECT_ROOT / "third_party" / "turboquant_mlx"
        if not vendored_path.exists():
            raise RuntimeError(
                "Vendored TurboQuant code is missing at third_party/turboquant_mlx."
            )

        try:
            import mlx.core as mx
        except ImportError as exc:
            raise RuntimeError(
                "TurboQuant requires the `mlx` package in the active virtualenv."
            ) from exc

        try:
            from mlx_lm import load
        except ImportError as exc:
            raise RuntimeError(
                "TurboQuant requires the `mlx-lm` package in the active virtualenv."
            ) from exc

        try:
            from mlx_lm.generate import generate_step
            from mlx_lm.sample_utils import make_sampler
        except ImportError as exc:
            raise RuntimeError(
                "Unable to import `generate_step` and sampling helpers from mlx-lm."
            ) from exc

        from third_party.turboquant_mlx.patch import apply as apply_turboquant_patch

        apply_turboquant_patch()

        self.mx = mx
        self.generate_step = generate_step
        self.make_sampler = make_sampler
        self.model, self.tokenizer = load(model_name)
        self.eos_token_ids = self._resolve_eos_token_ids()

    def _resolve_eos_token_ids(self) -> set[int]:
        token_ids = getattr(self.tokenizer, "eos_token_ids", None)
        if token_ids:
            return {int(token_id) for token_id in token_ids}

        token_id = getattr(self.tokenizer, "eos_token_id", None)
        if token_id is None:
            return set()
        return {int(token_id)}

    def tokenize_messages(self, messages: Sequence[Any]):
        """Render chat messages using the model's chat template."""
        chat_messages = _langchain_messages_to_chat(messages)
        if getattr(self.tokenizer, "chat_template", None):
            template_kwargs = {
                "tokenize": True,
                "add_generation_prompt": True,
            }
            if supports_no_think(provider="turboquant", model_name=self.model_name):
                template_kwargs["enable_thinking"] = False
            try:
                prompt = self.tokenizer.apply_chat_template(
                    chat_messages,
                    **template_kwargs,
                )
            except TypeError:
                template_kwargs.pop("enable_thinking", None)
                prompt = self.tokenizer.apply_chat_template(
                    chat_messages,
                    **template_kwargs,
                )
        else:
            prompt_text = "\n\n".join(
                f"{item['role'].upper()}: {item['content']}" for item in chat_messages
            )
            prompt = self.tokenizer.encode(prompt_text)

        if isinstance(prompt, dict):
            prompt = prompt.get("input_ids", [])

        return self.mx.array(prompt)

    def generate(self, prompt_tokens, *, max_tokens: int, temperature: float) -> str:
        """Generate text with a fresh TurboQuant prompt cache."""
        sampler = self.make_sampler(temp=max(temperature, 0.0))
        prompt_cache = build_turboquant_prompt_cache(
            self.model,
            bits=self.bits,
            group_size=self.group_size,
            variant=self.variant,
        )

        generated_tokens: List[int] = []
        for token, _ in self.generate_step(
            prompt_tokens,
            self.model,
            max_tokens=max_tokens,
            sampler=sampler,
            prompt_cache=prompt_cache,
        ):
            token_id = int(token)
            if token_id in self.eos_token_ids:
                break
            generated_tokens.append(token_id)

        if not generated_tokens:
            return ""

        return str(self.tokenizer.decode(generated_tokens)).strip()


class TurboQuantChatModel:
    """LangChain-like adapter for TurboQuant/MLX chat inference."""

    _runtime = None
    _runtime_key = None
    _runtime_lock = Lock()

    def __init__(
        self,
        temperature: float = 0.1,
        max_tokens: int = TURBOQUANT_MAX_TOKENS,
        runtime=None,
    ):
        self.temperature = temperature
        self.max_tokens = max_tokens
        self._local_runtime = runtime

    @classmethod
    def _get_shared_runtime(cls):
        key = (
            TURBOQUANT_MODEL,
            TURBOQUANT_BITS,
            TURBOQUANT_GROUP_SIZE,
            TURBOQUANT_VARIANT,
        )
        with cls._runtime_lock:
            if cls._runtime is None or cls._runtime_key != key:
                print(f"Using TurboQuant MLX: {TURBOQUANT_MODEL} ({TURBOQUANT_VARIANT})")
                cls._runtime = _TurboQuantMLXRuntime(
                    model_name=TURBOQUANT_MODEL,
                    bits=TURBOQUANT_BITS,
                    group_size=TURBOQUANT_GROUP_SIZE,
                    variant=TURBOQUANT_VARIANT,
                )
                cls._runtime_key = key
        return cls._runtime

    def invoke(self, messages: Sequence[Any]) -> SimpleChatResponse:
        """Generate a chat completion and return an object with `.content`."""
        runtime = self._local_runtime or self._get_shared_runtime()
        runtime_model_name = getattr(runtime, "model_name", TURBOQUANT_MODEL)
        prepared_messages = append_no_think(
            messages,
            provider="turboquant",
            model_name=runtime_model_name,
        )
        prompt_tokens = runtime.tokenize_messages(prepared_messages)
        content = runtime.generate(
            prompt_tokens,
            max_tokens=self.max_tokens,
            temperature=self.temperature,
        )
        return SimpleChatResponse(content=content)


def get_llm(temperature: float = 0.1, max_tokens: Optional[int] = None):
    """Get the configured LLM instance."""
    provider = LLM_PROVIDER.lower()

    if provider == "turboquant":
        return TurboQuantChatModel(
            temperature=temperature,
            max_tokens=max_tokens or TURBOQUANT_MAX_TOKENS,
        )

    if provider == "gemini":
        from langchain_google_genai import ChatGoogleGenerativeAI

        if not GOOGLE_API_KEY:
            raise ValueError("GOOGLE_API_KEY not set")
        kwargs = {
            "model": GEMINI_MODEL,
            "google_api_key": GOOGLE_API_KEY,
            "temperature": temperature,
        }
        if max_tokens is not None:
            kwargs["max_output_tokens"] = max_tokens
        return ChatGoogleGenerativeAI(
            **kwargs,
        )

    raise ValueError(f"Unknown provider: {provider}")


if __name__ == "__main__":
    print(f"Provider: {LLM_PROVIDER}")

    try:
        llm = get_llm()
        print(f"LLM: {type(llm).__name__}")
    except Exception as exc:
        print(f"Error: {exc}")
