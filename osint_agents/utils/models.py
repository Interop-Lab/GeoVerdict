"""Shared model client construction and invocation helpers."""

import os
import logging
import time
import asyncio
import weakref
from typing import Any, Optional, List, Dict, Sequence, Tuple
from dotenv import load_dotenv
from osint_agents.utils.logger import get_logger
from osint_agents.utils.image_utils import prepare_image_for_locator
from osint_agents.utils import llm_latency
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, SystemMessage
from tenacity import (
    retry,
    stop_after_attempt,
    wait_exponential,
    retry_if_exception,
    before_sleep_log,
)

logger = get_logger(__name__)
load_dotenv()

# Optional LangSmith integration.
try:
    from langsmith import Client

    LANGSMITH_AVAILABLE = True
except ImportError:
    Client = None
    LANGSMITH_AVAILABLE = False


def setup_langsmith() -> Optional[Any]:
    """Configure LangSmith tracing when the required environment is present."""
    # Check whether tracing is explicitly enabled.
    tracing_enabled = os.getenv("LANGCHAIN_TRACING_V2", "false").lower() == "true"

    # A configured API key also enables tracing.
    api_key = os.getenv("LANGCHAIN_API_KEY")
    api_url = os.getenv("LANGCHAIN_ENDPOINT")
    project_name = os.getenv("LANGCHAIN_PROJECT", "osint-geolocation")

    if not tracing_enabled:
        if api_key:
            tracing_enabled = True
            logger.info(
                "LangSmith API key found in environment, enabling LangSmith tracing"
            )
        else:
            logger.debug("LangSmith is not enabled")
            return None

    if not api_key:
        logger.warning("LangSmith is enabled but LANGCHAIN_API_KEY is not set")
        return None

    # Mirror configuration into the environment variables read by LangChain.
    os.environ["LANGCHAIN_TRACING_V2"] = "true"
    os.environ["LANGCHAIN_API_KEY"] = api_key
    if api_url:
        os.environ["LANGCHAIN_ENDPOINT"] = api_url
    os.environ["LANGCHAIN_PROJECT"] = project_name

    # Create the optional client object when the package is available.
    if not LANGSMITH_AVAILABLE:
        logger.warning(
            "LangSmith is not installed. Install it with: pip install langsmith"
        )
        logger.info("LangSmith tracing is enabled via environment variables")
        logger.info(f"  - Project: {project_name}")
        return None

    try:
        client = Client(api_key=api_key, api_url=api_url)
        logger.info("LangSmith tracing is enabled")
        logger.info(f"  - Project: {project_name}")
        logger.info(f"  - API Key: {'set' if api_key else 'unset'}")
        logger.info("  - Client: initialized")
        return client
    except Exception as e:
        logger.warning(f"Failed to initialize LangSmith client: {e}")
        logger.info("LangSmith tracing is enabled, but client initialization failed")
        return None


# Initialize optional LangSmith tracing once at module import.
langsmith_client = setup_langsmith()

import socket

def _get_active_proxy_port() -> Optional[int]:
    # Check 8001 first (benchmark platform proxy)
    try:
        with socket.create_connection(("127.0.0.1", 8001), timeout=0.05):
            return 8001
    except Exception:
        pass
    # Check 8000 next (standalone proxy)
    try:
        with socket.create_connection(("127.0.0.1", 8000), timeout=0.05):
            return 8000
    except Exception:
        pass
    return None

class TimedChatOpenAI(ChatOpenAI):
    """``ChatOpenAI`` that records per-request latency for the dashboard.

    Wrapping the real provider instances (not just ``DynamicLoadBalancedChat``)
    ensures tool-bound invocations (agent ReAct loops via ``bind_tools``) are
    timed too — those bypass ``DynamicLoadBalancedChat._agenerate`` and call
    the provider directly. ``DynamicLoadBalancedChat`` stays untimed so each
    request is recorded exactly once.
    """

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        t0 = time.time()
        try:
            result = super()._generate(messages, stop, run_manager, **kwargs)
            llm_latency.record(time.time() - t0, ok=True)
            return result
        except Exception:
            llm_latency.record(time.time() - t0, ok=False)
            raise

    async def _agenerate(self, messages, stop=None, run_manager=None, **kwargs):
        t0 = time.time()
        try:
            result = await super()._agenerate(messages, stop, run_manager, **kwargs)
            llm_latency.record(time.time() - t0, ok=True)
            return result
        except Exception:
            llm_latency.record(time.time() - t0, ok=False)
            raise


# Default fallback model — unified OpenAI-compatible env vars.
_fallback_base_url = os.getenv("OPENAI_BASE_URL", "")
_fallback_model = os.getenv("OPENAI_MODEL_NAME", "qwen3.6-35b-a3b")
_active_port = _get_active_proxy_port()

# Fallback provider stored as *config* (not a materialized ChatOpenAI) and
# materialized per-event-loop on demand (see _get_fallback_for_current_loop).
# A single shared ChatOpenAI re-used across the per-task asyncio.run loops in
# benchmark_platform binds its httpx/asyncio primitives to the first loop and
# then raises "bound to a different event loop" on the next task; per-loop
# instances keep each loop's client to itself.
if _active_port is not None:
    _default_fallback_config: Dict[str, Any] = {
        "model": _fallback_model,
        "base_url": f"http://127.0.0.1:{_active_port}/v1",
        "api_key": os.getenv("OPENAI_API_KEY"),
        "default_headers": {"X-Upstream-Base-Url": _fallback_base_url},
        "temperature": 0,
        "extra_body": {"enable_thinking": False},
    }
else:
    _default_fallback_config: Dict[str, Any] = {
        "model": _fallback_model,
        "base_url": _fallback_base_url,
        "api_key": os.getenv("OPENAI_API_KEY"),
        "temperature": 0,
        "extra_body": {"enable_thinking": False},
    }

import random
from threading import Lock, local as threading_local
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import BaseMessage
from langchain_core.outputs import ChatResult
from langchain_core.callbacks import CallbackManagerForLLMRun, AsyncCallbackManagerForLLMRun

_providers_lock = Lock()

# Active provider configs (set via set_active_providers). Stored as raw dicts
# and materialized into TimedChatOpenAI instances *per event loop* (see below).
_active_providers_config: List[Dict[str, Any]] = []

# Per-event-loop caches of materialized ChatOpenAI instances. Keyed by the
# running loop so each asyncio.run loop (one per benchmark task) gets its own
# instance set; the WeakKeyDictionary drops the entry once that loop is GC'd
# (asyncio.run closes+drops the loop after each task -> no leak). For sync call
# sites with no running loop, fall back to a per-thread cache.
_providers_by_loop: "weakref.WeakKeyDictionary" = weakref.WeakKeyDictionary()
_fallback_by_loop: "weakref.WeakKeyDictionary" = weakref.WeakKeyDictionary()
_providers_by_thread = threading_local()
_fallback_by_thread = threading_local()


def _current_loop():
    """Return the running event loop, or None if called outside an async context."""
    try:
        return asyncio.get_running_loop()
    except RuntimeError:
        return None


def thinking_disable_params(
    model_name: str,
    enable_thinking: bool,
    thinking_budget: Optional[int] = None,
) -> Tuple[Dict[str, Any], Optional[int]]:
    """Return model-specific parameters that force thinking off.

    ``enable_thinking`` and ``thinking_budget`` remain in the signature for
    compatibility with saved provider configs, but are intentionally ignored.
    """
    # Benchmark runs are intentionally non-thinking across every agent and
    # provider.  Ignore stale/UI-supplied ``enable_thinking=True`` so Vision,
    # Supervisor, Slice, Geo, Critic and Validation use the same policy.
    enable_thinking = False
    thinking_budget = 0
    extra_body: Dict[str, Any] = {}
    max_tokens_override: Optional[int] = None
    name = (model_name or "").lower()
    if not enable_thinking:
        # Disable thinking through provider-specific request parameters.
        if name == "gpt-5.4":
            # OpenAI-style reasoning control.
            extra_body["reasoning"] = {"effort": "none"}
        elif name.startswith("gemini-3"):
            # Proxy-specific nesting is required for Gemini native thinking_config.
            # Do not request thought text in the response.
            extra_body["extra_body"] = {"google": {"thinking_config": {
                "thinking_level": "low", "include_thoughts": False}}}
        elif name.startswith("doubao"):
            # ARK endpoint thinking control.
            extra_body["thinking"] = {"type": "disabled"}
            # Raise the output cap so final location fields are not truncated.
            max_tokens_override = 16000
        elif name.startswith("qwen"):
            # Aliyun MaaS uses a non-OpenAI thinking parameter.
            extra_body["enable_thinking"] = False
        # Other providers use their endpoint defaults.
    return extra_body, max_tokens_override


def _materialize_provider(
    p: Dict[str, Any], active_port: Optional[int], thinking_budget: Optional[int] = None,
) -> TimedChatOpenAI:
    """Build a TimedChatOpenAI from one provider config dict.

    ``thinking_budget`` (when set and the provider has thinking enabled) caps the
    model's reasoning tokens via qwen3's ``thinking_budget`` extra_body param, so a
    thinking model cannot spiral to the output cap and emit an empty answer.
    """
    extra_body, max_tokens_override = thinking_disable_params(
        p.get("model"), False, 0
    )
    real_base = p["base_url"]
    if active_port is not None:
        return TimedChatOpenAI(
            model=p["model"],
            base_url=f"http://127.0.0.1:{active_port}/v1",
            api_key=p["api_key"],
            default_headers={"X-Upstream-Base-Url": real_base},
            temperature=0,
            extra_body=extra_body if extra_body else None,
            max_tokens=max_tokens_override,
            # Hard timeout with retries delegated to ainvoke_with_retry.
            timeout=float(os.environ.get("OSINT_LLM_CLIENT_TIMEOUT", "900")),
            max_retries=0,
        )
    return TimedChatOpenAI(
        model=p["model"],
        base_url=real_base,
        api_key=p["api_key"],
        temperature=0,
        extra_body=extra_body if extra_body else None,
        max_tokens=max_tokens_override,
        timeout=float(os.environ.get("OSINT_LLM_CLIENT_TIMEOUT", "900")),
        max_retries=0,
    )


def _materialize_providers(
    config: List[Dict[str, Any]], thinking_budget: Optional[int] = None,
) -> List[TimedChatOpenAI]:
    active_port = _get_active_proxy_port()
    instances: List[TimedChatOpenAI] = []
    for p in config:
        try:
            instances.append(_materialize_provider(p, active_port, thinking_budget))
        except Exception as e:
            logger.error(f"Failed to initialize provider {p.get('name')}: {e}")
    return instances


def _materialize_fallback(
    config: Dict[str, Any], thinking_budget: Optional[int] = None,
) -> TimedChatOpenAI:
    """Build the fallback TimedChatOpenAI from its config dict, injecting thinking_budget."""
    cfg = dict(config)
    extra_body, max_tokens_override = thinking_disable_params(
        cfg.get("model"), False, 0
    )
    cfg["extra_body"] = extra_body or None
    if max_tokens_override is not None:
        cfg["max_tokens"] = max_tokens_override
    # Match the main provider defaults while preserving explicit config values.
    cfg.setdefault("timeout", float(os.environ.get("OSINT_LLM_CLIENT_TIMEOUT", "900")))
    cfg.setdefault("max_retries", 0)
    return TimedChatOpenAI(**cfg)


def set_active_providers(providers: List[Dict[str, Any]]):
    """Store active provider configs and invalidate per-loop instance caches.

    Instances are materialized lazily per event loop (one ChatOpenAI per loop)
    so the shared ``langchain_vl_llm`` proxy never re-uses one provider across
    different asyncio loops (which would raise "bound to a different event
    loop").
    """
    global _active_providers_config
    new_config = [
        {**p, "enable_thinking": False}
        for p in providers
        if p.get("active", False)
    ]
    with _providers_lock:
        _active_providers_config = new_config
        _providers_by_loop.clear()
        _providers_by_thread.__dict__.clear()


def _get_providers_for_current_loop(
    thinking_budget: Optional[int] = None,
) -> List[TimedChatOpenAI]:
    """Materialized provider instances for the current loop (or thread).

    Cached per (loop, thinking_budget): a vision agent with a capped thinking
    budget gets its own provider instances (with thinking_budget injected) distinct
    from the uncapped providers used by other agents on the same loop.
    """
    loop = _current_loop()
    if loop is not None:
        with _providers_lock:
            inner = _providers_by_loop.get(loop)
            if inner is None:
                inner = {}
                _providers_by_loop[loop] = inner
            bucket = inner.get(thinking_budget)
            if bucket is None:
                bucket = _materialize_providers(list(_active_providers_config), thinking_budget)
                inner[thinking_budget] = bucket
        return bucket
    # Sync context (no running loop): per-thread cache keyed by thinking_budget.
    inner = getattr(_providers_by_thread, "providers", None)
    if inner is None:
        with _providers_lock:
            inner = getattr(_providers_by_thread, "providers", None)
            if inner is None:
                inner = {}
                _providers_by_thread.providers = inner
    bucket = inner.get(thinking_budget)
    if bucket is None:
        with _providers_lock:
            bucket = inner.get(thinking_budget)
            if bucket is None:
                bucket = _materialize_providers(list(_active_providers_config), thinking_budget)
                inner[thinking_budget] = bucket
    return bucket


def _get_fallback_for_current_loop(
    config: Dict[str, Any], thinking_budget: Optional[int] = None,
) -> TimedChatOpenAI:
    """Materialized fallback instance for the current loop (or thread)."""
    if not config:
        raise RuntimeError(
            "No fallback provider config available; set_active_providers() not called?"
        )
    loop = _current_loop()
    if loop is not None:
        with _providers_lock:
            inner = _fallback_by_loop.get(loop)
            if inner is None:
                inner = {}
                _fallback_by_loop[loop] = inner
            inst = inner.get(thinking_budget)
            if inst is None:
                inst = _materialize_fallback(config, thinking_budget)
                inner[thinking_budget] = inst
        return inst
    inner = getattr(_fallback_by_thread, "fallbacks", None)
    if inner is None:
        with _providers_lock:
            inner = getattr(_fallback_by_thread, "fallbacks", None)
            if inner is None:
                inner = {}
                _fallback_by_thread.fallbacks = inner
    inst = inner.get(thinking_budget)
    if inst is None:
        with _providers_lock:
            inst = inner.get(thinking_budget)
            if inst is None:
                inst = _materialize_fallback(config, thinking_budget)
                inner[thinking_budget] = inst
    return inst


def select_active_provider(thinking_budget: Optional[int] = None):
    """Pick a random active provider for the current loop (or None if unset).

    Loop-aware: each event loop gets its own materialized provider instances so
    they are never shared across loops. ``thinking_budget`` further partitions
    the cache so a capped-thinking caller (e.g. the vision agent) gets distinct
    instances with the budget injected.
    """
    providers = _get_providers_for_current_loop(thinking_budget)
    if providers:
        return random.choice(providers)
    return None

class DynamicLoadBalancedChat(BaseChatModel):
    default_model: Any = None  # fallback provider *config* (dict), resolved per loop
    # Optional cap on the model's reasoning tokens (qwen3 thinking_budget). When set,
    # materialized providers/fallback inject it into extra_body so a thinking model
    # cannot burn the whole output budget on reasoning and emit an empty answer.
    thinking_budget: Optional[int] = None

    def bind_tools(
        self,
        tools: Sequence[Any],
        *,
        tool_choice: Optional[Any] = None,
        **kwargs: Any,
    ) -> Any:
        """Delegate tool binding to a real ``ChatOpenAI`` provider.

        The wrapper only overrides ``_generate``/``_agenerate`` (which forward
        kwargs to the picked provider) and never implemented ``bind_tools``.
        The inherited ``BaseChatModel.bind_tools`` raises ``NotImplementedError``,
        so every tool-calling agent (e.g. VisionAgent via ``create_agent``)
        crashed silently before any LLM call when run through ``main.py`` (where
        ``set_active_providers`` is not called). Delegating to a real
        ``ChatOpenAI`` formats tools to the OpenAI schema (via
        ``convert_to_openai_tool``) and produces a properly bound runnable.

        The provider is resolved per event loop, so the returned bound model
        must be invoked on the same loop that bound it (benchmark_platform
        constructs the coordinator inside the per-task asyncio.run loop for
        this reason).
        """
        target = select_active_provider(self.thinking_budget) or _get_fallback_for_current_loop(self.default_model, self.thinking_budget)
        return target.bind_tools(tools, tool_choice=tool_choice, **kwargs)

    def _generate(
        self,
        messages: List[BaseMessage],
        stop: Optional[List[str]] = None,
        run_manager: Optional[CallbackManagerForLLMRun] = None,
        **kwargs: Any,
    ) -> ChatResult:
        llm = select_active_provider(self.thinking_budget) or _get_fallback_for_current_loop(self.default_model, self.thinking_budget)
        return llm._generate(messages, stop, run_manager, **kwargs)

    async def _agenerate(
        self,
        messages: List[BaseMessage],
        stop: Optional[List[str]] = None,
        run_manager: Optional[AsyncCallbackManagerForLLMRun] = None,
        **kwargs: Any,
    ) -> ChatResult:
        llm = select_active_provider(self.thinking_budget) or _get_fallback_for_current_loop(self.default_model, self.thinking_budget)
        return await llm._agenerate(messages, stop, run_manager, **kwargs)

    @property
    def _llm_type(self) -> str:
        return "dynamic-load-balanced-chat"

# Wrap langchain models with dynamic proxy. default_model holds the fallback
# *config* (resolved per loop); providers come from set_active_providers.
langchain_vl_llm = DynamicLoadBalancedChat(default_model=_default_fallback_config)
langchain_llm = langchain_vl_llm

# Thinking is disabled for every benchmark agent, including VisionAgent.
# Keep this explicit zero so the provider cache cannot materialize a separate
# thinking-enabled vision client through a stale environment variable.
_VISION_THINKING_BUDGET = 0


def make_vision_llm() -> DynamicLoadBalancedChat:
    """Vision-agent LLM with thinking explicitly disabled."""
    return DynamicLoadBalancedChat(
        default_model=_default_fallback_config,
        thinking_budget=_VISION_THINKING_BUDGET,
    )


def _is_retryable_error(exception: Exception) -> bool:
    """Return whether an exception is likely transient and worth retrying."""
    # Network connection errors.
    if isinstance(exception, (ConnectionError, ConnectionResetError, TimeoutError)):
        return True

    # Check type names for SDK exceptions that may not be imported here.
    exception_type_name = type(exception).__name__
    retryable_types = [
        "ConnectionError",
        "ConnectionResetError",
        "TimeoutError",
        "ConnectionAbortedError",
        "ConnectionRefusedError",
        "OSError",
    ]

    if exception_type_name in retryable_types:
        return True

    # Windows socket errors that commonly indicate transient remote closure.
    if hasattr(exception, "winerror"):
        if exception.winerror in [10054, 10053, 10060, 10061]:
            return True

    # Include localized transient-network wording where providers surface it.
    error_msg = str(exception).lower()
    retryable_keywords = [
        "connection",
        "timeout",
        "reset",
        "aborted",
        "refused",
        "network",
        "remote host",
        "远程主机",
    ]

    if any(keyword in error_msg for keyword in retryable_keywords):
        return True

    if "429" in error_msg or "rate limit" in error_msg or "too many requests" in error_msg:
        return True

    status = getattr(exception, "status_code", None)
    if status in (429, 502, 503, 504):
        return True

    if type(exception).__name__ in (
        "RateLimitError",
        "APIStatusError",
        "InternalServerError",
        "ServiceUnavailableError",
    ):
        return True

    return False


def _vl_messages_to_langchain(messages: List[Dict[str, Any]]) -> List[Any]:
    """Convert multimodal message dicts into LangChain messages."""
    from langchain_core.messages import AIMessage

    lc_messages = []
    for msg in messages:
        if not isinstance(msg, dict):
            continue
        role = (msg.get("role") or "").strip().lower()
        content = msg.get("content")

        if role == "system":
            if isinstance(content, str):
                lc_messages.append(SystemMessage(content=content))
            elif isinstance(content, list):
                texts = [
                    c.get("text", "")
                    for c in content
                    if isinstance(c, dict) and "text" in c
                ]
                if texts:
                    lc_messages.append(SystemMessage(content="\n".join(texts)))
            continue

        if role == "user":
            if isinstance(content, str):
                lc_messages.append(HumanMessage(content=content))
                continue
            if not isinstance(content, list):
                continue
            parts = []
            for block in content:
                if not isinstance(block, dict):
                    continue
                if "image" in block:
                    path = block["image"]
                    if path and os.path.isfile(path):
                        url = prepare_image_for_locator(path)
                    else:
                        url = path if isinstance(path, str) else ""
                    parts.append({"type": "image_url", "image_url": {"url": url}})
                elif "text" in block:
                    parts.append({"type": "text", "text": block["text"]})
            if parts:
                lc_messages.append(HumanMessage(content=parts))
            continue

        if role == "assistant":
            if isinstance(content, str):
                lc_messages.append(AIMessage(content=content))
            elif isinstance(content, list):
                for c in content:
                    if isinstance(c, dict) and c.get("text"):
                        lc_messages.append(AIMessage(content=c["text"]))
                        break
    return lc_messages


@retry(
    retry=retry_if_exception(_is_retryable_error),
    stop=stop_after_attempt(5),
    wait=wait_exponential(multiplier=1, min=2, max=30),
    before_sleep=before_sleep_log(logger, logging.WARNING),
    reraise=True,
)
def call_vl(messages: List[Dict[str, Any]]) -> str:
    """Invoke the shared vision-language model and return text content."""
    lc_messages = _vl_messages_to_langchain(messages)
    if not lc_messages:
        return ""
    result = langchain_vl_llm.invoke(lc_messages)
    return getattr(result, "content", None) or str(result) or ""

__all__ = [
    "langchain_llm",
    "langchain_vl_llm",
    "langsmith_client",
    "setup_langsmith",
    "call_vl",
    "_is_retryable_error",
]
