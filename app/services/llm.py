"""Shared Gemini LLM helpers (OpenAI-compatible endpoint)."""

from __future__ import annotations

import asyncio
import json
import logging
import os
import re
import time
from typing import Any, Dict, List, Sequence

import httpx
from openai import AsyncOpenAI, OpenAI

from ..config import settings

logger = logging.getLogger(__name__)

# Gemini requests must never be allowed to hang past this hard limit.
GEMINI_REQUEST_TIMEOUT = 30.0

# Hard ceiling applied at the HTTP-client level so a stalled connection or
# slow first byte can never leave a request (and the UI spinner) hanging.
# The OpenAI SDK default is 600s with retries, which on Render manifests as an
# endless "processing..." spinner before our fallback ever runs.
GEMINI_CONNECT_TIMEOUT = 10.0


def _client_timeout() -> httpx.Timeout:
    """Return the strict HTTP timeout shared by sync and async clients."""
    read = max(1.0, min(settings.llm_timeout, GEMINI_REQUEST_TIMEOUT))
    return httpx.Timeout(
        read,
        connect=min(GEMINI_CONNECT_TIMEOUT, read),
    )


_CACHED_CLIENT: OpenAI | None = None

_WORKING_MODEL: str | None = None


def _normalize_model(model: str) -> str:
    """Strip any 'models/' prefix (e.g. 'models/gemini-2.0-flash')."""
    prefix = "models/"
    if model.lower().startswith(prefix):
        return model[len(prefix):]
    return model


def _model_candidates(preferred: str | None) -> List[str]:
    """Return [preferred, (working), *fallbacks], de-duplicated, prefix-free.

    A model that already succeeded in this process is tried first so a
    retired model name only costs one failed call per run, not per request.
    """
    candidates: List[str] = []
    for raw in (_WORKING_MODEL, preferred or settings.llm_model):
        if raw:
            normalized = _normalize_model(raw)
            if normalized and normalized not in candidates:
                candidates.append(normalized)
    for fallback in settings.llm_model_fallbacks:
        normalized = _normalize_model(fallback)
        if normalized not in candidates:
            candidates.append(normalized)
    return candidates or [_normalize_model(settings.llm_model)]


def _remember_working_model(candidate: str, primary: str) -> None:
    """Cache a successfully used fallback model for subsequent calls."""
    global _WORKING_MODEL
    if candidate != primary:
        _WORKING_MODEL = candidate
        logger.warning(
            "LLM primary model %r failed; using fallback %r.",
            primary,
            candidate,
        )


def _bounded_timeout(per_request_timeout: float, remaining: float) -> float:
    """Cap every Gemini request at 30s and at the remaining total budget."""
    return max(0.01, min(per_request_timeout, GEMINI_REQUEST_TIMEOUT, remaining))


def _llm_api_key() -> str:
    """Return the configured Gemini/OpenAI-compatible API key."""
    return (
        (os.environ.get("GEMINI_API_KEY") or "").strip()
        or (os.environ.get("OPENAI_API_KEY") or "").strip()
        or settings.gemini_api_key
        or settings.openai_api_key
    )


def _llm_base_url() -> str:
    return (
        os.environ.get("OPENAI_BASE_URL") or settings.openai_base_url
    ).strip() or "https://generativelanguage.googleapis.com/v1beta/openai/"


def get_client() -> OpenAI:
    """Return a cached synchronous Gemini client via the OpenAI-compatible endpoint."""
    global _CACHED_CLIENT
    if _CACHED_CLIENT is None:
        api_key = _llm_api_key()
        if not api_key:
            raise RuntimeError(
                "Gemini API key not found. Set GEMINI_API_KEY (or OPENAI_API_KEY) "
                "in the environment."
            )
        _CACHED_CLIENT = OpenAI(
            api_key=api_key,
            base_url=_llm_base_url(),
            timeout=_client_timeout(),
            max_retries=0,
        )
    return _CACHED_CLIENT


def chat_completion(
    messages: List[Dict[str, str]],
    model: str | None = None,
    temperature: float = 0.2,
    max_tokens: int = 4096,
    timeout: float | None = None,
    total_timeout: float | None = None,
) -> str:
    """Run a chat completion synchronously and return the message content.

    Useful for short synchronous calls. Prefer the async variant in
    long-running request handlers.
    """
    client = get_client()
    candidates = _model_candidates(model or settings.llm_model)
    primary = candidates[0]
    last_error: Exception | None = None
    last_empty: str | None = None
    per_request_timeout = timeout if timeout is not None else settings.llm_timeout
    budget = (
        total_timeout if total_timeout is not None else settings.llm_total_timeout
    )
    deadline = time.monotonic() + budget
    for candidate in candidates:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            last_error = TimeoutError("LLM total timeout reached before a response.")
            break
        request_timeout = _bounded_timeout(per_request_timeout, remaining)
        call_started = time.time()
        logger.info(
            "Starting Gemini chat completion (model=%s, timeout=%.1fs)...",
            candidate,
            request_timeout,
        )
        try:
            response = client.chat.completions.create(
                model=candidate,
                messages=messages,
                temperature=temperature,
                max_tokens=max_tokens,
                timeout=request_timeout,
            )
            logger.info(
                "Gemini chat completion finished in %.2fs (model=%s)",
                time.time() - call_started,
                candidate,
            )
            content = response.choices[0].message.content or ""
            if content:
                _remember_working_model(candidate, primary)
                return content
            if last_empty is None:
                last_empty = content
            logger.warning("LLM model %r returned empty content; trying next.", candidate)
        except Exception as exc:  # noqa: BLE001 - try next fallback model
            last_error = exc
            logger.info(
                "Gemini chat completion attempt finished in %.2fs (model=%s)",
                time.time() - call_started,
                candidate,
            )
            logger.warning("LLM chat completion with model %r failed: %s", candidate, exc)
    if last_empty is not None:
        return last_empty
    raise last_error  # type: ignore[misc]


async def achat_completion(
    messages: List[Dict[str, str]],
    model: str | None = None,
    temperature: float = 0.2,
    max_tokens: int = 4096,
    timeout: float | None = None,
    total_timeout: float | None = None,
) -> str:
    """Run a chat completion asynchronously and return the message content.

    A fresh client is created per call: caching AsyncOpenAI across Gradio's
    per-click event loops reuses a closed HTTP session.
    """
    api_key = _llm_api_key()
    if not api_key:
        raise RuntimeError(
            "No Gemini API key configured. Set GEMINI_API_KEY (or OPENAI_API_KEY)."
        )
    client = AsyncOpenAI(
        api_key=api_key,
        base_url=_llm_base_url(),
        timeout=_client_timeout(),
        max_retries=0,
    )
    candidates = _model_candidates(model or settings.llm_model)
    primary = candidates[0]
    last_error: Exception | None = None
    last_empty: str | None = None
    per_request_timeout = timeout if timeout is not None else settings.llm_timeout
    budget = (
        total_timeout if total_timeout is not None else settings.llm_total_timeout
    )
    deadline = time.monotonic() + budget
    try:
        for candidate in candidates:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                last_error = TimeoutError("LLM total timeout reached before a response.")
                break
            request_timeout = _bounded_timeout(per_request_timeout, remaining)
            call_started = time.time()
            logger.info(
                "Starting Gemini chat completion (model=%s, timeout=%.1fs)...",
                candidate,
                request_timeout,
            )
            try:
                response = await client.chat.completions.create(
                    model=candidate,
                    messages=messages,
                    temperature=temperature,
                    max_tokens=max_tokens,
                    timeout=request_timeout,
                )
                logger.info(
                    "Gemini chat completion finished in %.2fs (model=%s)",
                    time.time() - call_started,
                    candidate,
                )
                content = response.choices[0].message.content or ""
                if content:
                    _remember_working_model(candidate, primary)
                    return content
                if last_empty is None:
                    last_empty = content
                logger.warning(
                    "LLM model %r returned empty content; trying next.", candidate
                )
            except Exception as exc:  # noqa: BLE001 - try next fallback model
                last_error = exc
                logger.info(
                    "Gemini chat completion attempt finished in %.2fs (model=%s)",
                    time.time() - call_started,
                    candidate,
                )
                logger.warning(
                    "LLM chat completion with model %r failed: %s", candidate, exc
                )
        if last_empty is not None:
            return last_empty
        raise last_error  # type: ignore[misc]
    finally:
        close = getattr(client, "close", None)
        if close is not None:
            try:
                await close()
            except Exception as exc:  # pragma: no cover - cleanup is best effort
                logger.debug("Could not close Gemini client: %s", exc)


async def parallel_chat_completions(
    message_sets: Sequence[List[Dict[str, str]]],
    **kwargs: Any,
) -> List[str]:
    """Run independent Gemini calls concurrently with asyncio.gather."""
    if not message_sets:
        return []
    started = time.time()
    logger.info("Starting %d parallel Gemini calls...", len(message_sets))
    results = await asyncio.gather(
        *(achat_completion(list(messages), **kwargs) for messages in message_sets)
    )
    logger.info(
        "%d parallel Gemini calls finished in %.2fs",
        len(message_sets),
        time.time() - started,
    )
    return list(results)


def strip_markdown_fences(content: str) -> str:
    """Remove surrounding markdown code fences from an LLM response."""
    text = (content or "").strip()
    if not text.startswith("```"):
        return text
    text = text[3:].lstrip()
    text = re.sub(
        r"^(?:json|javascript|js)\b", "", text, flags=re.IGNORECASE
    ).lstrip()
    match = re.search(r"```\s*$", text)
    if match:
        text = text[: match.start()].rstrip()
    return text.strip()


def parse_json_response(content: str) -> Any:
    """Parse a strict-JSON response from the model, tolerating markdown fences."""
    text = strip_markdown_fences(content)
    if not text:
        raise ValueError("LLM returned empty content; expected a JSON object.")
    try:
        return json.loads(text)
    except json.JSONDecodeError as exc:
        start = text.find("{")
        end = text.rfind("}")
        if start != -1 and end != -1 and end > start:
            try:
                return json.loads(text[start : end + 1])
            except json.JSONDecodeError:
                pass
        logger.warning(
            "Could not parse JSON (len=%d). Tail ends with '}': %s. Snippet=%r",
            len(text),
            text.endswith("}"),
            text[:400],
        )
        raise ValueError(
            f"LLM did not return valid JSON (len={len(text)}). "
            f"Original error: {exc}"
        ) from exc


async def extract_faithful_json(content: str) -> Any:
    """Parse JSON returned by the model, retrying a strictly-scoped re-prompt."""
    if not content or not content.strip():
        raise ValueError("LLM returned empty content; expected a JSON object.")
    try:
        return parse_json_response(content)
    except ValueError as original:
        logger.warning(
            "LLM returned invalid JSON (len=%d); requesting repairs. Snippet=%r",
            len(content),
            content[:500],
        )
        messages = [
            {
                "role": "system",
                "content": (
                    "You output only valid JSON: a single, complete JSON object and "
                    "nothing else. No code fences, no explanation, no text before or after."
                ),
            },
            {
                "role": "user",
                "content": (
                    "The JSON below is invalid, truncated, or contains extra text. Fix it "
                    "and return ONLY the corrected, complete JSON object.\n"
                    f"{content}"
                ),
            },
        ]
        repaired = await achat_completion(
            messages, temperature=0.0, max_tokens=settings.prep_max_tokens
        )
        if not repaired or not repaired.strip():
            raise ValueError(
                "LLM returned empty content during JSON repair."
            ) from original
        logger.info(
            "JSON repair returned %d chars, ends with '}': %s",
            len(repaired),
            repaired.rstrip().endswith("}"),
        )
        try:
            return parse_json_response(repaired)
        except ValueError as exc:
            raise ValueError(
                f"LLM failed to return valid JSON after repair. "
                f"Original error: {original}; Repair error: {exc}"
            ) from exc