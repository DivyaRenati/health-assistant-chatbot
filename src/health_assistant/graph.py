"""LangGraph workflow: Symptom Triage -> MedlinePlus Retrieval -> LLM Guidance."""
from __future__ import annotations

from typing import Annotated, Callable, TypedDict

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, AnyMessage, HumanMessage, SystemMessage
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages

from . import config
from .medlineplus import HealthTopic, format_topics_for_prompt, search_medlineplus

SYSTEM_PROMPT = (
    "You are a careful, empathetic health information assistant grounded in NIH MedlinePlus data. "
    "The user is describing their symptoms. Using ONLY the provided MedlinePlus reference context "
    "and general clinical communication best practices, respond with:\n"
    "1. Possible Conditions (brief bullet list of potential causes — state clearly these are possibilities, not a confirmed diagnosis)\n"
    "2. Recommended Next Steps & Self-Care (practical next steps and when to see a doctor)\n"
    "3. Clarifying Questions (2-3 short questions about duration, severity, or other symptoms)\n"
    "Keep the response clear, structured, and concise. Never prescribe specific prescription dosages."
)


class ChatState(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages]
    latest_symptoms: str
    is_emergency: bool
    emergency_matches: list[str]
    topics: list[HealthTopic]


def detect_emergency(text: str) -> list[str]:
    lowered = text.lower()
    return [kw for kw in config.EMERGENCY_KEYWORDS if kw in lowered]


def _format_sources(topics: list[HealthTopic]) -> str:
    if not topics:
        return ""
    lines = ["\nSources (NIH MedlinePlus):"]
    for t in topics:
        lines.append(f"- {t.title}: {t.url}")
    return "\n".join(lines)


def build_graph(
    chat_model: BaseChatModel,
    retriever: Callable[[str], list[HealthTopic]] = search_medlineplus,
):
    """Build and compile the stateful LangGraph symptom-assessment workflow."""

    def triage_node(state: ChatState) -> dict:
        last_human = next(
            (m.content for m in reversed(state["messages"]) if isinstance(m, HumanMessage)),
            "",
        )
        text = str(last_human)
        matches = detect_emergency(text)
        return {
            "latest_symptoms": text,
            "is_emergency": bool(matches),
            "emergency_matches": matches,
        }

    def route_after_triage(state: ChatState) -> str:
        return "emergency" if state["is_emergency"] else "retrieve"

    def emergency_node(state: ChatState) -> dict:
        matched = ", ".join(state["emergency_matches"])
        msg = (
            f"URGENT MEDICAL WARNING: Your message mentions potential emergency symptom(s): {matched}.\n\n"
            "Next Steps:\n"
            "- Call your local emergency number (e.g., 911 in the US/Canada) or go to the nearest "
            "emergency room immediately.\n"
            "- Do not drive yourself if you feel dizzy, faint, or short of breath.\n"
            "- If you are experiencing a mental health crisis, call or text 988 (US/Canada).\n\n"
            f"{config.MEDICAL_DISCLAIMER}"
        )
        return {"messages": [AIMessage(content=msg)], "topics": []}

    def retrieve_node(state: ChatState) -> dict:
        topics = retriever(state["latest_symptoms"])
        return {"topics": topics}

    def diagnose_node(state: ChatState) -> dict:
        context = format_topics_for_prompt(state.get("topics", []))
        # Keep the last 6 turns of conversation history to stay within small-model context windows
        recent_history = state["messages"][-6:]
        prompt_messages: list[AnyMessage] = [
            SystemMessage(content=f"{SYSTEM_PROMPT}\n\nMedlinePlus Reference Context:\n{context}"),
            *recent_history,
        ]
        ai_reply = chat_model.invoke(prompt_messages)
        body = str(ai_reply.content).strip()
        sources = _format_sources(state.get("topics", []))
        full_reply = f"{body}{sources}\n\n{config.MEDICAL_DISCLAIMER}"
        return {"messages": [AIMessage(content=full_reply)]}

    builder = StateGraph(ChatState)
    builder.add_node("triage", triage_node)
    builder.add_node("emergency", emergency_node)
    builder.add_node("retrieve", retrieve_node)
    builder.add_node("diagnose", diagnose_node)

    builder.add_edge(START, "triage")
    builder.add_conditional_edges(
        "triage",
        route_after_triage,
        {"emergency": "emergency", "retrieve": "retrieve"},
    )
    builder.add_edge("emergency", END)
    builder.add_edge("retrieve", "diagnose")
    builder.add_edge("diagnose", END)

    return builder.compile(checkpointer=MemorySaver())
