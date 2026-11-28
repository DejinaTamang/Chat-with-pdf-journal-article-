"""CLI for the RAG app.

    python main.py index docs/*.pdf            # build the index (saved to ./index)
    python main.py ask "What is the main result?"
    python main.py chat                        # interactive questions
"""
from __future__ import annotations

import argparse
import os
import sys

from rag import config
from rag.embeddings import FastEmbedder
from rag.llm import GroqLLM
from rag.pipeline import Answer, RAGPipeline


def build_llm():
    if not os.getenv("GROQ_API_KEY"):
        print("Note: GROQ_API_KEY not set. Showing retrieved passages only.\n", file=sys.stderr)
        return None
    return GroqLLM()


def print_answer(answer: Answer) -> None:
    print(answer.text)
    print("\nSources:")
    for s in answer.sources:
        print(f"  [{s.number}] {s.label}  (score {s.score:.2f})")
    if answer.invalid:
        print(f"Warning: answer cites non-existent sources {answer.invalid}")


def cmd_index(args) -> int:
    pipe = RAGPipeline(FastEmbedder(config.EMBED_MODEL))
    count = pipe.ingest(args.files)
    if count == 0:
        print("No text found in the given files.", file=sys.stderr)
        return 1
    pipe.save(args.index)
    print(f"Indexed {count} chunks into {args.index}")
    return 0


def load_pipeline(index_dir: str) -> RAGPipeline:
    return RAGPipeline.load(index_dir, FastEmbedder(config.EMBED_MODEL), llm=build_llm())


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="RAG with Groq")
    sub = parser.add_subparsers(dest="command", required=True)

    p_index = sub.add_parser("index", help="Index PDF/TXT/MD files")
    p_index.add_argument("files", nargs="+")
    p_index.add_argument("--index", default=str(config.DEFAULT_INDEX_DIR))

    p_ask = sub.add_parser("ask", help="Ask one question")
    p_ask.add_argument("question")
    p_ask.add_argument("--index", default=str(config.DEFAULT_INDEX_DIR))
    p_ask.add_argument("-k", type=int, default=None, help="number of passages to retrieve")

    p_chat = sub.add_parser("chat", help="Interactive questions")
    p_chat.add_argument("--index", default=str(config.DEFAULT_INDEX_DIR))

    args = parser.parse_args(argv)
    if args.command == "index":
        return cmd_index(args)

    try:
        pipe = load_pipeline(args.index)
    except FileNotFoundError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    if args.command == "ask" and args.k:
        pipe.top_k = args.k

    if args.command == "ask":
        print_answer(pipe.ask(args.question))
    else:
        print("Ask about your documents. Type 'exit' to quit.")
        while True:
            try:
                q = input("\nYou: ").strip()
            except (EOFError, KeyboardInterrupt):
                break
            if q.lower() in {"exit", "quit"}:
                break
            if q:
                print_answer(pipe.ask(q))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
