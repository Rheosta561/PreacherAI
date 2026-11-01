"""LangChain agent access to Preacher Clan's OAuth protected MCP tools."""
from __future__ import annotations

import logging
import os
from pathlib import Path

from app.core.config import settings
from app.llm.groq_client import groq_llm

logger = logging.getLogger(__name__)
WRITE_TOOL_NAMES = {"update_workout_split"}


async def create_fitness_agent(oauth_access_token: str, *, checkpointer):
    """Create an agent bound to the user represented by an MCP OAuth token.

    Backend MCP OAuth performs authentication, scope enforcement, rate limits,
    and user binding. Never pass a REST login token or a caller-provided user ID.
    """
    if not settings.PREACHERCLAN_MCP_URL:
        raise RuntimeError("PREACHERCLAN_MCP_URL is not configured")
    if not oauth_access_token or any(char.isspace() for char in oauth_access_token):
        raise ValueError("A valid MCP OAuth access token is required")

    from langchain_mcp_adapters.client import MultiServerMCPClient
    from langchain.agents import create_agent
    from langchain.agents.middleware import HumanInTheLoopMiddleware
    from nemoguardrails.integrations.langchain.middleware import GuardrailsMiddleware

    client = MultiServerMCPClient({
        "preacherclan": {
            "transport": "streamable_http",
            "url": settings.PREACHERCLAN_MCP_URL,
            "headers": {"Authorization": f"Bearer {oauth_access_token}"},
        }
    })
    tools = await client.get_tools()
    # NeMo's NIM engine honors NIM_ENDPOINT_URL when no endpoint is in YAML.
    os.environ.setdefault("NIM_ENDPOINT_URL", settings.NVIDIA_NIM_BASE_URL)
    guardrails_path = Path(settings.NEMO_GUARDRAILS_CONFIG)
    if not guardrails_path.is_absolute():
        guardrails_path = Path(__file__).resolve().parents[2] / guardrails_path
    guardrails = GuardrailsMiddleware(config_path=str(guardrails_path))
    human_review = HumanInTheLoopMiddleware(
        interrupt_on={
            tool.name: {
                "allowed_decisions": ["approve", "edit", "reject"],
                "description": "Review this workout split change before it is saved.",
            }
            for tool in tools
            if tool.name in WRITE_TOOL_NAMES
        },
        description_prefix="Human approval required before workout changes.",
    )
    agent = create_agent(
        model=groq_llm,
        tools=tools,
        system_prompt=(
            "You are the Preacher Clan fitness instructor. Use MCP tools for "
            "the authenticated user's profile and workout split. User identity "
            "comes from OAuth; never ask for or pass a user ID. Read the current "
            "split before replacing days when needed. Ask before writes if the "
            "requested change is ambiguous. MCP update calls require explicit "
            "user intent and granted write scope. Follow tool descriptions on "
            "exercise fields, video links, and confirmation. Do not diagnose or "
            "treat injuries; recommend a qualified clinician for medical concerns."
        ),
        middleware=[guardrails, human_review],
        checkpointer=checkpointer,
    )
    return agent


async def invoke_fitness_agent(
    oauth_access_token: str,
    *,
    thread_id: str,
    message: str,
    checkpointer,
    decision: dict | None = None,
):
    """Invoke or resume a guarded agent thread.

    A pending write pauses with LangGraph interrupt metadata. The caller must
    present that proposal to the user and call again with an approve/edit/reject
    decision before execution can continue.
    """
    if not thread_id or not thread_id.strip():
        raise ValueError("A stable thread_id is required for human review")
    agent = await create_fitness_agent(oauth_access_token, checkpointer=checkpointer)
    config = {"configurable": {"thread_id": thread_id}}
    payload = {"messages": [message]} if decision is None else {"decisions": [decision]}
    return await agent.ainvoke(payload, config=config)
