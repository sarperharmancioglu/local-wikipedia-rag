"""Simple terminal chat interface for local RAG."""

from __future__ import annotations

import os

from src.config import ensure_dirs
from src.rag_pipeline import RAGPipeline


def _clear_terminal() -> None:
    if os.name == "nt":
        os.system("cls")
    else:
        os.system("clear")


def main() -> None:
    """Start interactive CLI chat loop with command support."""
    ensure_dirs()
    rag = RAGPipeline()
    show_context = False
    chat_history: list[dict[str, str]] = []

    print("Local Wikipedia RAG Assistant (CLI)")
    print("Commands:")
    print("  /exit         Quit")
    print("  /clear        Clear terminal and chat state")
    print("  /context on   Show retrieved context")
    print("  /context off  Hide retrieved context")
    print("")

    while True:
        user_input = input(">>> ").strip()
        if not user_input:
            continue

        command = user_input.lower()
        if command == "/exit":
            print("Goodbye.")
            break
        if command == "/clear":
            chat_history = []
            _clear_terminal()
            print("Chat state cleared.")
            continue
        if command == "/context on":
            show_context = True
            print("Context mode is now ON.")
            continue
        if command == "/context off":
            show_context = False
            print("Context mode is now OFF.")
            continue

        chat_history.append({"role": "user", "content": user_input})
        result = rag.answer_question(user_input, show_context=show_context)
        answer = result.get("answer", "I don't know.")
        chat_history.append({"role": "assistant", "content": answer})
        print(f"\nAnswer: {answer}")

        if show_context:
            chunks = result.get("source_chunks", [])
            if not chunks:
                print("Retrieved Context: None")
            else:
                print("Retrieved Context:")
                for idx, chunk in enumerate(chunks, start=1):
                    entity_name = chunk.get("entity_name", "Unknown")
                    entity_type = chunk.get("entity_type", "unknown")
                    source_url = chunk.get("source_url", "")
                    score = float(chunk.get("score", 0.0))
                    print(f"{idx}. {entity_name} ({entity_type}) | score={score:.3f}")
                    if source_url:
                        print(f"   source: {source_url}")
                    print(f"   text: {chunk.get('text', '')[:400]}...")
            print("")


if __name__ == "__main__":
    main()
