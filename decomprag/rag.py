"""Query decomposition over data/text: split the question, search for each part, answer once.

    uv run rag.py index
    uv run rag.py ask "your question" [--per-part 4] [--parts 4]

An LLM breaks the question into up to --parts sub-questions, for example one per
paper. Each gets its own vector search, and the answer is written from all the
passages found, with duplicates removed. Unlike agentic RAG there is no second
look: the plan is made once, before any results are read.
"""
import argparse
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "shared"))
import llm
import vectors


def parse_parts(reply: str, question: str, most: int) -> list[str]:
    """The sub-questions in the reply, or the question itself if there are none."""
    try:
        parts = json.loads(re.search(r"\[.*\]", reply, re.DOTALL).group())
        parts = [str(p).strip() for p in parts if str(p).strip()]
    except (AttributeError, TypeError, ValueError):
        parts = []
    return list(dict.fromkeys(parts))[:most] or [question]


def split(question: str, papers: list[str], most: int) -> list[str]:
    reply = llm.chat(
        f"These papers can be searched: {', '.join(papers)}.\n\n# Question\n{question}\n\n"
        f"Break the question into at most {most} self-contained search questions, each covering one "
        "thing to look up, for example one per paper or one per item compared. If it asks for one thing "
        "only, give just that question. Reply with only a JSON list of strings.", 400)
    return parse_parts(reply, question, most)


def ask(question: str, per_part: int, most: int) -> None:
    index = vectors.VectorIndex()
    parts = split(question, sorted({source for source, _ in index.passages}), most)
    chosen: list[int] = []
    for part in parts:
        print("Search:", part)
        chosen += [i for i in index.rank(part)[:per_part] if i not in chosen]
    print("Sources:", [index.passages[i][0] for i in chosen])
    context = "\n\n".join(f"[{index.passages[i][0]}]\n{index.passages[i][1]}" for i in chosen)
    print("\nAnswer:\n" + llm.answer(question, context))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("index")
    query = commands.add_parser("ask")
    query.add_argument("question", nargs="+")
    query.add_argument("--per-part", type=int, default=4, help="passages found for each sub-question")
    query.add_argument("--parts", type=int, default=4, help="most sub-questions")
    args = parser.parse_args()
    if args.command == "index":
        vectors.build()
    elif args.per_part < 1 or args.parts < 1:
        parser.error("--per-part and --parts must be at least 1")
    else:
        ask(" ".join(args.question), args.per_part, args.parts)


if __name__ == "__main__":
    main()
