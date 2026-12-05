"""Fitness-only streaming agent with web search and Preacher Clan MCP tools."""
from __future__ import annotations

import json
import logging
from collections.abc import AsyncIterator

from langchain_core.messages import HumanMessage, RemoveMessage, SystemMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph.message import REMOVE_ALL_MESSAGES

from app.core.config import settings
from app.core.langfuse import start_chat_observation
from app.services.fitness_agent import (
    create_fitness_agent,
    exchange_login_token_for_mcp,
    validate_user_mcp_token,
)
from app.services.fitness_search import fitness_web_search, youtube_video_search
from app.services.fitness_guardrails import (
    BLOCKED_INPUT_MESSAGE,
    BLOCKED_OUTPUT_MESSAGE,
    is_in_scope,
)
from app.services.rag_service import retrieve_training_passages

logger = logging.getLogger(__name__)
checkpointer = InMemorySaver()


async def clear_agent_conversation(conversation_id: str, login_access_token: str) -> None:
    _, subject = await exchange_login_token_for_mcp(login_access_token)
    await checkpointer.adelete_thread(f"{subject}:{conversation_id}")


async def authenticate_chat_request(
    login_access_token: str, user_mcp_token: str | None = None
) -> tuple[str, str]:
    if user_mcp_token:
        return await validate_user_mcp_token(login_access_token, user_mcp_token)
    return await exchange_login_token_for_mcp(login_access_token)


def _ui_type(tool_name: str) -> str:
    return {
        "get_user_context": "profile_card",
        "get_current_workout_split": "workout_split",
        "update_workout_split": "workout_update",
        "fitness_web_search": "fitness_sources",
        "youtube_video_search": "fitness_sources",
        "search_training_manual": "training_references",
    }.get(tool_name, "tool_result")


def _structured_tool_output(output):
    content = getattr(output, "content", output)
    if isinstance(content, str):
        try:
            return json.loads(content)
        except (ValueError, TypeError):
            return content
    if isinstance(content, list):
        parsed = []
        for block in content:
            if isinstance(block, dict) and isinstance(block.get("text"), str):
                text = block["text"]
                try:
                    parsed.append(json.loads(text))
                except (ValueError, TypeError):
                    parsed.append(text)
            else:
                parsed.append(block)
        if len(parsed) == 1:
            return parsed[0]
        return parsed
    return content


def _message_text(message) -> str:
    content = getattr(message, "content", "")
    if isinstance(content, str):
        return content
    return json.dumps(content, ensure_ascii=False, default=str)


def _estimate_tokens(messages) -> int:
    # Conservative portable estimate; no local tokenizer/model download needed.
    return sum(max(1, len(_message_text(message)) // 4) + 4 for message in messages)


def _history_for_summary(messages) -> str:
    rows = []
    for message in messages:
        role = getattr(message, "type", message.__class__.__name__.lower())
        rows.append(f"{role}: {_message_text(message)}")
    return "\n\n".join(rows)


def _content_text(content) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(
            str(part.get("text", "")) if isinstance(part, dict) else str(part)
            for part in content
        )
    return ""


def _assistant_text_from_state(output) -> str:
    if hasattr(output, "content"):
        return _content_text(output.content) if getattr(output, "type", "") == "ai" else ""
    messages = output.get("messages", []) if isinstance(output, dict) else output
    if not isinstance(messages, (list, tuple)):
        return ""

    latest_user_index = max(
        (index for index, message in enumerate(messages) if getattr(message, "type", "") == "human"),
        default=-1,
    )
    if latest_user_index < 0:
        return ""

    current_turn_messages = messages[latest_user_index + 1 :]
    for message in reversed(current_turn_messages):
        if getattr(message, "type", "") == "ai":
            text = _content_text(getattr(message, "content", ""))
            # Do not fall back to an assistant answer from an earlier turn if
            # this turn ended with an empty tool-call message.
            return text if text.strip() else ""
    return ""


async def _compact_if_needed(agent, config, current_message: str) -> AsyncIterator[dict]:
    """Stream a summary and replace old checkpoint messages before the next turn."""
    snapshot = await agent.aget_state(config)
    if any(getattr(task, "interrupts", ()) for task in getattr(snapshot, "tasks", ())):
        return
    history = list(snapshot.values.get("messages", []))
    if not history:
        return
    projected = [*history, HumanMessage(content=current_message)]
    tokens_before = _estimate_tokens(projected)
    context_limit = settings.GROQ_CONTEXT_WINDOW_TOKENS
    trigger_at = int(context_limit * settings.CONTEXT_COMPACTION_THRESHOLD)
    if tokens_before < trigger_at:
        return

    user_turns = [i for i, item in enumerate(history) if getattr(item, "type", "") == "human"]
    if not user_turns:
        return
    # Retain recent turns, but leave at least one older turn to compact. If
    # pressure comes from a single long turn, summarize that whole prior turn.
    keep_turns = min(max(0, settings.CONTEXT_KEEP_RECENT_TURNS), len(user_turns) - 1)
    recent_start = user_turns[-keep_turns] if keep_turns else len(history)
    older_messages = history[:recent_start]
    recent_messages = history[recent_start:]
    if not older_messages:
        return

    yield {
        "type": "context_compaction",
        "phase": "started",
        "estimated_tokens": tokens_before,
        "context_window_tokens": context_limit,
    }
    from langchain_groq import ChatGroq

    summarizer = ChatGroq(
        model=settings.GROQ_MODEL,
        api_key=settings.GROQ_API_KEY,
        temperature=0,
        max_tokens=settings.CONTEXT_SUMMARY_MAX_TOKENS,
    )
    prompt = [
        SystemMessage(
            content=(
                "Compact the earlier turns of this fitness assistant conversation. "
                "Preserve user goals, constraints, preferences, decisions, workout "
                "facts, and unresolved follow-ups that matter later. Do not invent "
                "facts. Omit secrets and irrelevant small talk. Return only a concise "
                "memory summary for the next assistant turn."
            )
        ),
        HumanMessage(content=_history_for_summary(older_messages)),
    ]
    summary_parts: list[str] = []
    async for chunk in summarizer.astream(prompt):
        text = _content_text(chunk.content)
        if text:
            summary_parts.append(text)
            yield {"type": "context_compaction_delta", "content": text}
    summary = "".join(summary_parts).strip()
    if not summary:
        raise RuntimeError("Groq returned an empty conversation summary")

    compacted = [
        RemoveMessage(id=REMOVE_ALL_MESSAGES),
        SystemMessage(content=f"Persistent conversation summary:\n{summary}"),
        *recent_messages,
    ]
    await agent.aupdate_state(config, {"messages": compacted})
    tokens_after = _estimate_tokens([*compacted[1:], HumanMessage(content=current_message)])
    yield {
        "type": "context_compaction",
        "phase": "completed",
        "estimated_tokens_before": tokens_before,
        "estimated_tokens_after": tokens_after,
        "context_window_tokens": context_limit,
    }


async def stream_chat_response(
    conversation_id: str,
    message: str,
    mcp_token: str,
    subject: str,
    approval_decision: str | None = None,
) -> AsyncIterator[dict]:
    """Yield versioned UI events for a backend-validated user principal."""
    yield {"type": "status", "status": "thinking"}
    observation = start_chat_observation(
        user_id=subject,
        session_id=conversation_id,
        message=message,
    )
    response_text = ""
    approval_pending = False
    try:
        if approval_decision is None:
            input_allowed = await is_in_scope(message, "user")
            if not input_allowed:
                response_text = BLOCKED_INPUT_MESSAGE
                yield {"type": "text_delta", "content": BLOCKED_INPUT_MESSAGE}
                yield {"type": "done"}
                if observation is not None:
                    try:
                        observation.update(output=response_text)
                    except Exception:
                        logger.exception("Could not annotate blocked Langfuse chat span")
                return

        async for item in _stream_chat_response_events(
            conversation_id,
            message,
            mcp_token,
            subject,
            approval_decision,
        ):
            if item.get("type") == "text_delta":
                response_text += str(item.get("content", ""))
            elif item.get("type") == "approval_required":
                approval_pending = True
            yield item
        if observation is not None:
            try:
                observation.update(
                    output=response_text
                    or (
                        "Workout update awaiting approval"
                        if approval_pending
                        else "Workout update decision processed"
                    )
                )
            except Exception:
                logger.exception("Could not annotate Langfuse chat span")
    except Exception as exc:
        if observation is not None:
            try:
                observation.update(
                    level="ERROR",
                    status_message=type(exc).__name__,
                )
            except Exception:
                logger.exception("Could not annotate failed Langfuse chat span")
        raise
    finally:
        if observation is not None:
            try:
                observation.end()
            except Exception:
                logger.exception("Could not finish Langfuse chat span")


async def _stream_chat_response_events(
    conversation_id: str,
    message: str,
    mcp_token: str,
    subject: str,
    approval_decision: str | None,
) -> AsyncIterator[dict]:
    # Keep slow network search and model calls off FastAPI's event loop.
    from langchain_core.tools import tool

    search_tool = tool(fitness_web_search)
    youtube_search_tool = tool(youtube_video_search)

    @tool
    async def search_training_manual(query: str) -> list[dict]:
        """Search the Preacher Clan physical activity training manual and return page-cited passages."""
        import asyncio
        docs = await asyncio.to_thread(retrieve_training_passages, query)
        return [
            {
                "page": doc.metadata.get("page_number"),
                "text": doc.page_content,
                "source": doc.metadata.get("source"),
            }
            for doc in docs
        ]

    agent = await create_fitness_agent(
        mcp_token,
        checkpointer=checkpointer,
        extra_tools=[
            search_tool,
            youtube_search_tool,
            search_training_manual,
        ],
    )
    config = {"configurable": {"thread_id": f"{subject}:{conversation_id}"}}
    if approval_decision is None:
        async for item in _compact_if_needed(agent, config, message):
            yield item
    if approval_decision:
        from langgraph.types import Command
        agent_input = Command(resume={"decisions": [{"type": approval_decision}]})
    else:
        agent_input = {"messages": [HumanMessage(content=message)]}
    approval_pending = False
    pending_approval = None
    pending_ui_components: list[dict] = []
    async for event in agent.astream_events(
        agent_input, config=config, version="v2"
    ):
        kind = event.get("event")
        name = event.get("name", "")
        data = event.get("data", {})
        if kind == "on_chat_model_stream":
            # Hold all assistant text until the single final output check passes.
            continue
        elif kind == "on_tool_start":
            yield {"type": "tool_start", "tool": name}
        elif kind == "on_tool_end":
            rendered = _structured_tool_output(data.get("output"))
            pending_ui_components.append(
                {"type": "ui_component", "component": _ui_type(name), "data": rendered}
            )
        elif kind == "on_chain_end":
            output = data.get("output")
            if isinstance(output, dict) and output.get("__interrupt__"):
                approval_pending = True
                pending_approval = output["__interrupt__"]
    if approval_pending:
        approval_text = json.dumps(pending_approval, ensure_ascii=False, default=str)
        if await is_in_scope(approval_text, "assistant", user_message=message):
            yield {"type": "approval_required", "data": pending_approval}
        else:
            yield {"type": "text_delta", "content": BLOCKED_OUTPUT_MESSAGE}
            approval_pending = False
    if not approval_pending:
        final_state = await agent.aget_state(config)
        final_text = _assistant_text_from_state(final_state.values)
        if final_text and final_text != BLOCKED_OUTPUT_MESSAGE:
            output_allowed = await is_in_scope(final_text, "assistant", user_message=message)
            if output_allowed:
                for component in pending_ui_components:
                    yield component
                yield {"type": "text_delta", "content": final_text}
            else:
                yield {"type": "text_delta", "content": BLOCKED_OUTPUT_MESSAGE}
        elif final_text == BLOCKED_OUTPUT_MESSAGE:
            yield {"type": "text_delta", "content": BLOCKED_OUTPUT_MESSAGE}
    if not approval_pending and not final_text:
        yield {
            "type": "error",
            "message": "The assistant finished without a response. Please try again.",
        }
    yield {"type": "done"}
