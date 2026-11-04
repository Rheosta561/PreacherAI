"""Agent that reports the current date and time from the server.

This is a standalone, public agent: it needs no MCP OAuth token, no user
binding, and no guardrails, because the server clock is not user-specific data.
It exposes a single `get_current_server_datetime` tool and answers questions
like "what time is it?" or "what is today's date?" using the server's clock.
"""
from __future__ import annotations

import logging
from datetime import datetime, timezone

from app.core.config import settings

logger = logging.getLogger(__name__)


def get_current_server_datetime() -> str:
    """Return the current date and time on the server (UTC).

    Use this tool whenever the user asks for the current date, time, day of the
    week, or anything that depends on "now". Never invent a date or time; always
    call this tool first and report exactly what it returns.
    """
    now = datetime.now(timezone.utc)
    return now.strftime("%A, %B %d, %Y at %I:%M:%S %p UTC")


from langchain_core.tools import tool  # noqa: E402

get_current_server_datetime_tool = tool(get_current_server_datetime)


def _build_agent(*, checkpointer=None):
    """Build the LangChain agent backed by the server-clock tool."""
    from langchain.agents import create_agent
    from langchain_groq import ChatGroq

    return create_agent(
        model=ChatGroq(
            model=settings.GROQ_MODEL,
            api_key=settings.GROQ_API_KEY,
        ),
        tools=[get_current_server_datetime_tool],
        system_prompt=(
            "You are a helpful assistant that reports the current date and time. "
            "Always call the get_current_server_datetime tool to learn the server's "
            "current date/time before answering. Report the date and time exactly "
            "as returned by the tool, in UTC, and mention that it is the server's "
            "clock. Do not guess or fabricate dates or times."
        ),
        checkpointer=checkpointer,
    )


async def create_datetime_agent(*, checkpointer=None):
    """Create a LangChain agent that can tell the current server date/time.

    Pass a `checkpointer` (e.g. LangGraph InMemorySaver) if you want to
    checkpoint conversation state across turns.
    """
    return _build_agent(checkpointer=checkpointer)


async def invoke_datetime_agent(message: str, thread_id: str = "default"):
    """Run the date/time agent once on a single message and return its text."""
    from langchain_core.messages import HumanMessage
    from langgraph.checkpoint.memory import InMemorySaver

    agent = await create_datetime_agent(checkpointer=InMemorySaver())
    config = {"configurable": {"thread_id": thread_id}}
    output = await agent.ainvoke(
        {"messages": [HumanMessage(content=message)]}, config=config
    )
    messages = output.get("messages", [])
    for message_obj in reversed(messages):
        if getattr(message_obj, "type", "") == "ai":
            content = getattr(message_obj, "content", "")
            if isinstance(content, str) and content.strip():
                return content
            if isinstance(content, list):
                text = "".join(
                    part.get("text", "") for part in content if isinstance(part, dict)
                )
                if text.strip():
                    return text
    return "I couldn't determine the current server date and time. Please try again."
