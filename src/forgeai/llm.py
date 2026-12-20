"""OpenAI-compatible LLM client with JSON repair/retry and budget tracking."""

from __future__ import annotations

import contextlib
import json
import os
import re
import threading
import time
from typing import Any, Optional, Type, TypeVar

from dotenv import load_dotenv
from openai import (
    APIConnectionError,
    APITimeoutError,
    InternalServerError,
    OpenAI,
    RateLimitError,
)
from pydantic import BaseModel, ValidationError

try:
    import httpx

    _HTTPX_TIMEOUT_ERRORS: tuple[type[BaseException], ...] = (httpx.TimeoutException,)
    _HTTPX_TRANSPORT_ERRORS: tuple[type[BaseException], ...] = (httpx.TransportError,)
except ImportError:
    _HTTPX_TIMEOUT_ERRORS = ()
    _HTTPX_TRANSPORT_ERRORS = ()

from forgeai.schemas import RunBudget

load_dotenv()

T = TypeVar("T", bound=BaseModel)


class BudgetExceededError(RuntimeError):
    """Raised when a factory run exceeds its token or latency budget."""


def _extract_json_block(text: str) -> str:
    """Extract a JSON object or array from raw model output, handling closed and unclosed <think> tags."""
    text = re.sub(r"<think>[\s\S]*?</think>", "", text, flags=re.IGNORECASE).strip()
    fence_match = re.search(r"```(?:json)?\s*([\s\S]*?)```", text, re.IGNORECASE)
    if fence_match:
        return fence_match.group(1).strip()

    open_think = re.search(r"<think>", text, flags=re.IGNORECASE)
    if open_think:
        before = text[: open_think.start()].strip()
        after = text[open_think.end() :].strip()
        if "{" not in before and "[" not in before:
            recovered = ""
            starts = [i for i in (after.find("{"), after.find("[")) if i != -1]
            if starts:
                s = min(starts)
                close_ch = "}" if after[s] == "{" else "]"
                e = after.rfind(close_ch)
                if e > s:
                    cand = after[s : e + 1]
                    try:
                        json.loads(cand)
                        recovered = cand
                    except json.JSONDecodeError:
                        recovered = ""
            text = recovered
        else:
            text = before

    first_brace = text.find("{")
    first_bracket = text.find("[")
    starts = [i for i in (first_brace, first_bracket) if i != -1]
    if not starts:
        return text

    start = min(starts)
    open_char = text[start]
    close_char = "}" if open_char == "{" else "]"
    end = text.rfind(close_char)
    if end > start:
        return text[start : end + 1]
    return text[start:]


def _should_disable_thinking(model: str) -> bool:
    """Return True if hidden reasoning traces should be disabled via chat_template_kwargs."""
    override = os.getenv("FORGEAI_DISABLE_THINKING", "").strip().lower()
    if override in {"1", "true", "yes", "on"}:
        return True
    if override in {"0", "false", "no", "off"}:
        return False
    return any(tok in (model or "").lower() for tok in ("nemotron-3", "qwen3", "qwen4"))


class LLMClient:
    """Thin, resilient wrapper around any OpenAI-compatible chat endpoint."""

    def __init__(
        self,
        base_url: Optional[str] = None,
        api_key: Optional[str] = None,
        model: Optional[str] = None,
        budget: Optional[RunBudget] = None,
        timeout: Optional[float] = None,
        enforce_budget: bool = True,
        fallback_model: Optional[str] = None,
        follow_redirects: bool = True,
    ) -> None:
        self.base_url = base_url or os.getenv("FORGEAI_BASE_URL", "http://localhost:11434/v1")
        self.api_key = api_key or os.getenv("FORGEAI_API_KEY", "ollama")
        self.model = model or os.getenv("FORGEAI_MODEL", "qwen2.5:7b-instruct")
        self.fallback_model = fallback_model
        self.timeout = (
            float(timeout)
            if timeout is not None
            else float(os.getenv("FORGEAI_TIMEOUT_SECONDS", "60"))
        )
        self.enforce_budget = enforce_budget
        self._budget_lock = threading.Lock()
        client_kwargs: dict[str, Any] = {
            "base_url": self.base_url,
            "api_key": self.api_key,
            "timeout": self.timeout,
            "max_retries": 0,
        }
        if not follow_redirects and _HTTPX_TIMEOUT_ERRORS:
            client_kwargs["http_client"] = httpx.Client(follow_redirects=False, timeout=self.timeout)
        self.client = OpenAI(**client_kwargs)
        self.budget = budget or RunBudget(
            max_tokens=int(os.getenv("FORGEAI_MAX_TOKENS", "400000")),
            max_latency_seconds=float(os.getenv("FORGEAI_MAX_LATENCY_SECONDS", "1200")),
        )

    def _lock_ctx(self) -> Any:
        lock = getattr(self, "_budget_lock", None)
        return lock if lock is not None else contextlib.nullcontext()

    def check_budget(self) -> None:
        """Raise BudgetExceededError if token or latency limits are exceeded."""
        if not getattr(self, "enforce_budget", True):
            return
        with self._lock_ctx():
            if self.budget.tokens_used >= self.budget.max_tokens:
                self.budget.stopped_early = True
                self.budget.stop_reason = (
                    f"Token budget exceeded ({self.budget.tokens_used} >= {self.budget.max_tokens})"
                )
                raise BudgetExceededError(self.budget.stop_reason)
            if self.budget.latency_seconds >= self.budget.max_latency_seconds:
                self.budget.stopped_early = True
                self.budget.stop_reason = (
                    f"Latency budget exceeded ({self.budget.latency_seconds:.1f}s >= "
                    f"{self.budget.max_latency_seconds:.1f}s)"
                )
                raise BudgetExceededError(self.budget.stop_reason)

    def chat(
        self,
        messages: list[dict[str, Any]],
        temperature: float = 0.2,
        tools: Optional[list[dict[str, Any]]] = None,
        json_mode: bool = False,
        max_tokens: int = 2048,
    ) -> tuple[Any, int, float]:
        """Execute a chat completion and return (message, tokens_used, latency_ms)."""
        self.check_budget()
        t0 = time.perf_counter()

        kwargs: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if tools:
            kwargs["tools"] = tools
            kwargs["tool_choice"] = "auto"
        if json_mode:
            kwargs["response_format"] = {"type": "json_object"}
        if _should_disable_thinking(self.model):
            kwargs["extra_body"] = {"chat_template_kwargs": {"enable_thinking": False}}

        resp = None
        timeout_retries = 0
        for attempt in range(6):
            try:
                resp = self.client.chat.completions.create(**kwargs)
                break
            except Exception as exc:
                err_str = str(exc).lower()
                # Fallback to primary model if a configured judge model is retired (410) or missing (404)
                if (
                    getattr(self, "fallback_model", None)
                    and self.fallback_model != self.model
                    and any(tok in err_str for tok in ("410", "404", "gone", "not found"))
                ):
                    self.model = str(self.fallback_model)
                    self.fallback_model = None
                    kwargs["model"] = self.model
                    if _should_disable_thinking(self.model):
                        kwargs["extra_body"] = {"chat_template_kwargs": {"enable_thinking": False}}
                    else:
                        kwargs.pop("extra_body", None)
                    continue
                # Fallback if provider rejects extra_body / chat_template_kwargs
                if "extra_body" in kwargs and any(
                    tok in err_str
                    for tok in (
                        "extra_body",
                        "chat_template_kwargs",
                        "enable_thinking",
                        "unrecognized",
                        "unexpected keyword",
                        "additional properties",
                    )
                ):
                    kwargs.pop("extra_body", None)
                    continue
                # Fallback if provider/model rejects or fails strict server-side json_object validation (e.g. Groq 400)
                if "response_format" in kwargs and any(
                    tok in err_str
                    for tok in ("response_format", "json_validate_failed", "failed to validate json", "failed_generation")
                ):
                    kwargs.pop("response_format", None)
                    continue
                # Fallback if provider returns 400 tool_use_failed on a malformed small-model tool call
                if "tools" in kwargs and "tool_use_failed" in err_str:
                    kwargs.pop("tools", None)
                    kwargs.pop("tool_choice", None)
                    continue
                is_timeout = (
                    isinstance(exc, (TimeoutError, APITimeoutError, *_HTTPX_TIMEOUT_ERRORS))
                    or ("timeout" in err_str)
                    or ("timed out" in err_str)
                )
                if is_timeout:
                    if timeout_retries < 2 and attempt < 5:
                        wait_s = min(8.0, 2.0 * (2**timeout_retries))
                        timeout_retries += 1
                        time.sleep(wait_s)
                        continue
                    if not str(exc).strip():
                        raise TimeoutError(
                            f"LLM request to '{self.model}' timed out after {self.timeout:.0f}s ({type(exc).__name__})"
                        ) from exc
                    raise
                is_transient = (
                    isinstance(
                        exc,
                        (APIConnectionError, RateLimitError, InternalServerError, *_HTTPX_TRANSPORT_ERRORS),
                    )
                    or any(
                        tok in err_str
                        for tok in ("429", "rate limit", "too many requests", "502", "503", "504", "connection")
                    )
                )
                if is_transient and attempt < 5:
                    wait_s = min(30.0, 2.0 * (2**attempt))
                    m_wait = re.search(r"try again in\s+([0-9.]+)\s*(ms|s)", err_str)
                    if m_wait:
                        val = float(m_wait.group(1))
                        wait_s = (val / 1000.0 if m_wait.group(2) == "ms" else val) + 1.0
                    time.sleep(min(wait_s, 65.0))
                    continue
                if not str(exc).strip():
                    raise RuntimeError(
                        f"LLM request to '{self.model}' failed with {type(exc).__name__}"
                    ) from exc
                raise

        if resp is None:
            raise RuntimeError("LLM request failed after maximum retries without a response.")

        elapsed_s = time.perf_counter() - t0
        tokens = int(getattr(getattr(resp, "usage", None), "total_tokens", 0) or 0)
        with self._lock_ctx():
            self.budget.tokens_used += tokens
            self.budget.latency_seconds += elapsed_s

        return resp.choices[0].message, tokens, elapsed_s * 1000.0

    def embed(
        self,
        texts: list[str],
        model: Optional[str] = None,
        input_type: Optional[str] = None,
        batch_size: Optional[int] = None,
    ) -> Optional[list[list[float]]]:
        """Compute batched dense embeddings via OpenAI-compatible /embeddings if configured."""
        embed_model = (model or os.getenv("FORGEAI_EMBEDDING_MODEL", "")).strip()
        if not embed_model or not texts or getattr(self, "client", None) is None:
            return None

        chunk_batch = max(
            1,
            batch_size if batch_size is not None else int(os.getenv("FORGEAI_EMBEDDING_BATCH_SIZE", "64")),
        )
        all_vectors: list[list[float]] = []

        try:
            for start in range(0, len(texts), chunk_batch):
                batch = texts[start : start + chunk_batch]
                kwargs: dict[str, Any] = {"model": embed_model, "input": batch}
                if input_type and embed_model.lower().startswith("nvidia/"):
                    kwargs["extra_body"] = {"input_type": input_type, "truncate": "END"}
                self.check_budget()
                t0 = time.perf_counter()
                try:
                    resp = self.client.embeddings.create(**kwargs)
                except BudgetExceededError:
                    raise
                except Exception:
                    if "extra_body" not in kwargs:
                        raise
                    kwargs.pop("extra_body", None)
                    resp = self.client.embeddings.create(**kwargs)
                elapsed_s = time.perf_counter() - t0
                tokens = int(getattr(getattr(resp, "usage", None), "total_tokens", 0) or 0)
                with self._lock_ctx():
                    self.budget.tokens_used += tokens
                    self.budget.latency_seconds += elapsed_s
                batch_vectors = [list(item.embedding) for item in resp.data]
                if len(batch_vectors) != len(batch):
                    return None
                all_vectors.extend(batch_vectors)
            return all_vectors if len(all_vectors) == len(texts) else None
        except BudgetExceededError:
            raise
        except Exception:
            return None

    def structured_chat(
        self,
        messages: list[dict[str, Any]],
        response_model: Type[T],
        temperature: float = 0.0,
        max_retries: int = 2,
    ) -> T:
        """Call the LLM and parse/repair output into a validated Pydantic model."""
        schema_json = json.dumps(response_model.model_json_schema(), indent=2)
        schema_instruction = (
            "Respond ONLY with a valid JSON object matching this JSON Schema. "
            "Do not include markdown fences or commentary.\n"
            f"Schema:\n{schema_json}"
        )

        working_messages = list(messages)
        if working_messages and working_messages[0]["role"] == "system":
            working_messages[0] = {
                "role": "system",
                "content": working_messages[0]["content"] + "\n\n" + schema_instruction,
            }
        else:
            working_messages.insert(0, {"role": "system", "content": schema_instruction})

        last_error: Optional[Exception] = None
        for attempt in range(max_retries + 1):
            msg, _, _ = self.chat(
                working_messages,
                temperature=temperature,
                json_mode=True,
                max_tokens=4096,
            )
            raw = (msg.content or "").strip()
            candidate = _extract_json_block(raw)
            if not candidate and attempt < max_retries:
                working_messages.append({"role": "assistant", "content": raw})
                working_messages.append(
                    {
                        "role": "user",
                        "content": (
                            "Your previous response was empty (likely truncated during reasoning). "
                            "Return ONLY the concise valid JSON object matching the schema with no reasoning preamble."
                        ),
                    }
                )
                continue
            try:
                data = json.loads(candidate)
                return response_model.model_validate(data)
            except (json.JSONDecodeError, ValidationError) as err:
                last_error = err
                if attempt < max_retries:
                    working_messages.append({"role": "assistant", "content": raw})
                    working_messages.append(
                        {
                            "role": "user",
                            "content": (
                                f"Your previous JSON was invalid: {err}\n"
                                "Fix the JSON and return ONLY the valid JSON object matching the schema."
                            ),
                        }
                    )

        raise ValueError(
            f"Failed to parse {response_model.__name__} after {max_retries + 1} attempts: {last_error}"
        )


def make_judge_client(base_llm: LLMClient) -> LLMClient:
    """Return an independent judge LLMClient when FORGEAI_JUDGE_MODEL is configured."""
    judge_model = os.getenv("FORGEAI_JUDGE_MODEL", "").strip()
    if not judge_model or getattr(base_llm, "client", None) is None:
        return base_llm
    judge_base_url = os.getenv("FORGEAI_JUDGE_BASE_URL", "").strip() or base_llm.base_url
    judge_api_key = os.getenv("FORGEAI_JUDGE_API_KEY", "").strip() or base_llm.api_key
    judge_llm = LLMClient(
        base_url=judge_base_url,
        api_key=judge_api_key,
        model=judge_model,
        budget=base_llm.budget,
        timeout=getattr(base_llm, "timeout", None),
        enforce_budget=getattr(base_llm, "enforce_budget", True),
        fallback_model=base_llm.model if judge_model != base_llm.model else None,
    )
    if getattr(base_llm, "_budget_lock", None) is not None:
        judge_llm._budget_lock = base_llm._budget_lock
    return judge_llm
