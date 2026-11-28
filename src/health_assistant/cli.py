"""Command-line interface for the Health Assistant Chatbot."""
from __future__ import annotations

import argparse
import uuid

from langchain_core.messages import HumanMessage

from . import config
from .graph import build_graph
from .llm import load_chat_model


def run_chat(model_id: str | None = None, single_query: str | None = None) -> None:
    print(f"Loading Hugging Face model ({model_id or config.HF_MODEL_ID})...")
    model = load_chat_model(model_id)
    app = build_graph(model)
    thread_id = str(uuid.uuid4())

    if single_query:
        result = app.invoke(
            {"messages": [HumanMessage(content=single_query)]},
            config={"configurable": {"thread_id": thread_id}},
        )
        print("\nAssistant:\n" + result["messages"][-1].content)
        return

    print("\nHealth Assistant Chatbot (NIH MedlinePlus + LangGraph + Hugging Face)")
    print("Describe your symptoms. Type '/reset' for a new session or '/quit' to exit.\n")

    while True:
        try:
            user_input = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye.")
            break
        if not user_input:
            continue
        if user_input.lower() in {"/quit", "/exit", "quit", "exit"}:
            print("Goodbye.")
            break
        if user_input.lower() == "/reset":
            thread_id = str(uuid.uuid4())
            print("Started a new conversation session.\n")
            continue

        result = app.invoke(
            {"messages": [HumanMessage(content=user_input)]},
            config={"configurable": {"thread_id": thread_id}},
        )
        print("\nAssistant:\n" + result["messages"][-1].content + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Health Assistant Chatbot")
    parser.add_argument("--model", help="Override Hugging Face model ID")
    parser.add_argument("--query", help="Run a single symptom query and exit")
    args = parser.parse_args()
    run_chat(model_id=args.model, single_query=args.query)


if __name__ == "__main__":
    main()
