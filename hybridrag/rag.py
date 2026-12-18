"""Hybrid RAG over data/text: keyword and vector search together, then an LLM reranks.

    uv run rag.py index
    uv run rag.py ask "your question" [--top 5] [--pool 30]

Vector search finds similar meanings; keyword search (BM25) finds exact names and
numbers. The two rankings are merged, then the LLM reads the best --pool passages
and picks the --top it will answer from.
"""
import argparse
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "shared"))
import llm
import vectors
from rank_bm25 import BM25Okapi

RRF_K = 60  # the usual constant for reciprocal rank fusion


def words(text: str) -> list[str]:
    return re.findall(r"\w+", text.lower())


def fuse(*rankings: list[int]) -> list[int]:
    """Merge rankings: an item scores 1 / (RRF_K + its place) in each."""
    scores: dict[int, float] = {}
    for ranking in rankings:
        for place, item in enumerate(ranking, 1):
            scores[item] = scores.get(item, 0) + 1 / (RRF_K + place)
    return sorted(scores, key=scores.get, reverse=True)


def picks(reply: str, count: int, top: int) -> list[int]:
    """Positions (from 0) the LLM chose. Anything missing is filled in the original order."""
    lists = re.findall(r"\[[\d,\s]*\d[\d,\s]*\]", reply)
    numbers = [int(n) - 1 for n in re.findall(r"\d+", lists[-1])] if lists else []
    return list(dict.fromkeys([n for n in numbers if 0 <= n < count] + list(range(count))))[:top]


def rerank(question: str, texts: list[str], top: int) -> list[int]:
    passages = "\n\n".join(f"<passage number={n}>\n{text}\n</passage>" for n, text in enumerate(texts, 1))
    reply = llm.chat(
        f"{passages}\n\n# Question\n{question}\n\nWhich {top} passages above are most useful for answering "
        "the question? Reply with only a JSON list of their numbers, best first, such as [3, 1].", 300)
    return picks(reply, len(texts), top)


def ask(question: str, top: int, pool: int) -> None:
    index = vectors.VectorIndex()
    scores = BM25Okapi([words(text) for text in index.search_texts]).get_scores(words(question))
    by_keyword = sorted((i for i in range(len(scores)) if scores[i] > 0), key=lambda i: -scores[i])
    candidates = [index.passages[i] for i in fuse(index.rank(question), by_keyword)[:pool]]
    chosen = [candidates[i] for i in rerank(question, [text for _, text in candidates], top)]
    print("Sources:", [source for source, _ in chosen])
    print("\nAnswer:\n" + llm.answer(question, "\n\n".join(f"[{source}]\n{text}" for source, text in chosen)))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("index")
    query = commands.add_parser("ask")
    query.add_argument("question", nargs="+")
    query.add_argument("--top", type=int, default=5, help="passages the answer is written from")
    query.add_argument("--pool", type=int, default=30, help="passages the LLM chooses from")
    args = parser.parse_args()
    if args.command == "index":
        vectors.build()
    elif not 1 <= args.top <= args.pool:
        parser.error("--top must be at least 1 and no more than --pool")
    else:
        ask(" ".join(args.question), args.top, args.pool)


if __name__ == "__main__":
    main()
