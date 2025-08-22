# ⋅⋆•°☙ orca_chat/llm.py ❧°•⋆⋅

import asyncio
from collections.abc import Callable, Coroutine, Hashable, Sequence
from os import getenv
from typing import Any, Final, cast

from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.tools import BaseTool
from langchain_openai import ChatOpenAI

__all__: Final = [
    "clear_llm_cache",
    "get_llm",
]

_MODEL_CACHE: dict[tuple[Hashable, ...], ChatOpenAI] = {}
_INFLIGHT: dict[tuple[Hashable, ...], asyncio.Task[ChatOpenAI]] = {}
_CACHE_LOCK = asyncio.Lock()


async def get_llm(
    *,
    model: str | None = None,
    base_url: str | None = None,
    tools: Sequence[BaseTool] | None = None,
    streaming: bool = True,
    callbacks: Sequence[BaseCallbackHandler] | None = None,
    **kwargs,
) -> ChatOpenAI:
    model = model or getenv("OPENAI_MODEL", "llama3")
    base_url = base_url or getenv("OPENAI_BASE_URL", "http://localhost:1234/v1")
    key = _get_key(model, base_url, streaming, kwargs)

    async def _factory():
        return ChatOpenAI(
            model=model, base_url=base_url, streaming=streaming, **kwargs
        )

    llm = await _get_llm(key, _factory)

    if tools:
        tb = set()
        dupes = [t.name for t in tools if t.name in tb or tb.add(t.name)]
        if dupes:
            raise ValueError(f"Duplicate tool name(s): {dupes}")
        llm = cast(ChatOpenAI, llm.bind_tools(tools))

    if callbacks:
        llm = cast(ChatOpenAI, llm.with_config(callbacks=callbacks))

    return llm


def clear_llm_cache() -> None:
    _MODEL_CACHE.clear()
    _INFLIGHT.clear()


async def _get_llm(
    key: tuple[Hashable, ...],
    factory: Callable[[], Coroutine[Any, Any, ChatOpenAI]],
) -> ChatOpenAI:
    if llm := _MODEL_CACHE.get(key):
        return llm

    async with _CACHE_LOCK:
        if (llm := _MODEL_CACHE.get(key)) is not None:
            return llm
        task = _INFLIGHT.get(key)
        if task is None:
            task = asyncio.create_task(factory())
            _INFLIGHT[key] = task

    try:
        llm = await task
        async with _CACHE_LOCK:
            _MODEL_CACHE[key] = llm
        return llm

    finally:
        async with _CACHE_LOCK:
            if _INFLIGHT.get(key) is task:
                _INFLIGHT.pop(key, None)


def _get_key(
    model: str,
    base_url: str,
    streaming: bool,
    kwargs: dict[str, Any],
) -> tuple[Hashable, ...]:
    extra = tuple(sorted((k, repr(v)) for k, v in kwargs.items()))
    return (model, base_url, streaming, extra)
