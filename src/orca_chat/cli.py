# ⋅⋆•°☙ orca_chat/cli.py ❧°•⋆⋅

import asyncio
import json
from collections.abc import AsyncIterator
from os import getenv
from pathlib import Path
from typing import cast

from langchain_core.callbacks import StreamingStdOutCallbackHandler
from langchain_core.messages import HumanMessage
from langchain_core.messages.base import messages_to_dict
from langchain_core.runnables import RunnableConfig

from .graph import make_graph
from .llm import get_llm
from .state import State, add_msgs

__all__ = [
    "run_cli",
]


def run_cli() -> None:
    try:
        asyncio.run(_chat())
    except KeyboardInterrupt:
        print("\nGoodbye!")
    except Exception:
        raise


async def _user_input() -> AsyncIterator[str]:
    loop = asyncio.get_running_loop()
    while True:
        try:
            line = await loop.run_in_executor(
                None, lambda: input("\n> ").strip()
            )
        except EOFError:
            break
        if line.lower() in {"/exit", "/quit", "/bye"}:
            break
        yield line


async def _chat() -> None:
    llm = await get_llm()
    graph = make_graph(llm=llm, tools=[]).compile()

    state: State = {"messages": []}
    config: RunnableConfig = {"callbacks": [StreamingStdOutCallbackHandler()]}

    async for line in _user_input():
        state = add_msgs(state, [HumanMessage(line)])
        try:
            reply = await graph.ainvoke(state, config=config)
            state = cast(State, reply)
            _to_json(state, getenv("LOG_FILE", "./logs/chat.json"))
        except asyncio.CancelledError:
            print("\nRequest cancelled.")
        except Exception:
            raise


def _to_json(state: State, path: str | Path):
    path = Path(path) if isinstance(path, str) else path
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "messages": messages_to_dict(state["messages"]),
    }
    path.write_text(json.dumps(payload, indent=2))
