"""Basic RAG over data/text: one vector search, then one LLM answer.

    uv run rag.py index
    uv run rag.py ask "your question" [--top 5]
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "shared"))
import llm
import vectors


def ask(question: str, top: int) -> None:
    index = vectors.VectorIndex()
    chosen = [index.passages[i] for i in index.rank(question)[:top]]
    print("Sources:", [source for source, _ in chosen])
    print("\nAnswer:\n" + llm.answer(question, "\n\n".join(f"[{source}]\n{text}" for source, text in chosen)))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("index")
    query = commands.add_parser("ask")
    query.add_argument("question", nargs="+")
    query.add_argument("--top", type=int, default=5, help="passages given to the LLM")
    args = parser.parse_args()
    if args.command == "index":
        vectors.build()
    elif args.top < 1:
        parser.error("--top must be at least 1")
    else:
        ask(" ".join(args.question), args.top)


if __name__ == "__main__":
    main()
