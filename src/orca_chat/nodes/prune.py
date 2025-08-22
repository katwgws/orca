# ⋅⋆•°☙ orca_chat/nodes/prune.py ❧°•⋆⋅

from textwrap import dedent
from typing import Final

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage
from langchain_core.runnables import RunnableConfig
from langgraph.graph.message import REMOVE_ALL_MESSAGES, RemoveMessage
from langgraph.graph.state import StateNode

from ..state import State

__all__: Final = [
    "prune_node",
]


_TEMPLATE = dedent("""
Write a brief précis summarizing the conversation so far; no more than a
paragraph. Emphasize important facts or documents discussed along with any
open questions.
""").strip()


def prune_node(
    llm: BaseChatModel, *, min_human_msgs: int, **llm_args
) -> StateNode:
    async def _run(state: State, config: RunnableConfig) -> State:
        # Generate/update the rolling summary over the full history.
        prompt = [*state["messages"], HumanMessage(_TEMPLATE)]
        reply = await llm.ainvoke(prompt, config=config, **llm_args)
        reply.name = "summary"

        # Find the index of the N-th most recent human message.
        msgs = state["messages"]
        idxs = [i for i, m in enumerate(msgs) if isinstance(m, HumanMessage)]

        if len(idxs) <= min_human_msgs:
            start = 0
        else:
            start = idxs[-min_human_msgs]
        tail = msgs[start:]

        # Replace transcript with the summary & tail slice.
        return {
            "messages": [
                RemoveMessage(REMOVE_ALL_MESSAGES),
                reply,
                *tail,
            ]  # type: ignore
        }

    return _run
