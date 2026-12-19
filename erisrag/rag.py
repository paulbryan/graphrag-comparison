"""Eris-style agentic RAG over data/text: an agent with hybrid search and section/document reads.

    uv run rag.py index                      (builds the contextual index; see shared/vectors.py)
    uv run rag.py ask "your question" [--steps 6]

Our version of the design behind Eris and eris-mcp (github.com/gkoos/eris), combined
with what scored best in this repo. Like eris-mcp it hands an LLM search tools and
lets it decide what to read:

  search        keyword (BM25) and vector search merged by reciprocal rank fusion,
                optionally in one paper, at most --per-paper passages from each paper
  get_section   the passages around a result. The extracted text has no headings, so
                a "section" here is the passage and the two on each side
  get_document  a whole paper, once per question, for questions that need all of it

With RERANK_PROVIDER set (see shared/rerank.py), each search reorders its best
RERANK_POOL (default 30) unread candidates with a reranker before choosing. Eris itself has no reranker.

The index is the contextual one (an LLM note on each passage), which helped basic RAG
most in this repo. Eris can do something similar with page titles (--embedding-context).
"""
import argparse
import json
import os
import re
import sys
from pathlib import Path

os.environ.setdefault("VECTOR_INDEX", "contextual")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "shared"))
import llm
import rerank
import vectors
from rank_bm25 import BM25Okapi

TOP_K, PER_PAPER, AROUND, RRF_K = 6, 3, 2, 60
POOL = int(os.getenv("RERANK_POOL", "30"))  # candidates a rerank provider chooses from


def words(text: str) -> list[str]:
    return re.findall(r"\w+", text.lower())


def fuse(*rankings: list[int]) -> list[int]:
    """Reciprocal rank fusion: an item scores 1 / (RRF_K + its place) in each ranking."""
    scores: dict[int, float] = {}
    for ranking in rankings:
        for place, item in enumerate(ranking, 1):
            scores[item] = scores.get(item, 0) + 1 / (RRF_K + place)
    return sorted(scores, key=scores.get, reverse=True)


class Library:
    """The index, the tools over it, and a record of what the agent has read."""

    def __init__(self) -> None:
        self.index = vectors.VectorIndex()
        self.passages = self.index.passages
        self.papers = sorted({source for source, _ in self.passages})
        self.bm25 = BM25Okapi([words(text) for text in self.index.search_texts])
        self.seen: set[int] = set()
        self.documents_read = 0

    def show(self, ids: list[int]) -> str:
        """Passages as text. Ones the agent already has are named, not repeated."""
        out = []
        for i in ids:
            source, text = self.passages[i]
            out.append(f"[passage {i}, {source}] " + ("(already shown above)" if i in self.seen else text))
            self.seen.add(i)
        return "\n\n".join(out) or "Nothing found."

    def search(self, query: str, paper: str | None = None) -> str:
        if paper and paper not in self.papers:
            return f"Unknown paper. Choose from {self.papers}"
        scores = self.bm25.get_scores(words(query))
        by_keyword = sorted((i for i in range(len(scores)) if scores[i] > 0), key=lambda i: -scores[i])
        ranked = [i for i in fuse(self.index.rank(query), by_keyword) if not paper or self.passages[i][0] == paper]
        if rerank.PROVIDER != "none":
            # Passages already read are in the conversation, so only new ones are reranked.
            pool = [i for i in ranked if i not in self.seen][:POOL]
            # The rest follow in fused order, so the per-paper cap can still fill the results.
            ranked = [pool[n] for n in rerank.rerank(query, [self.passages[i][1] for i in pool], TOP_K)] \
                + [i for i in ranked if i not in pool]
        chosen, per_paper = [], dict.fromkeys(self.papers, 0)
        for i in ranked:
            source = self.passages[i][0]
            if per_paper[source] < PER_PAPER:
                chosen.append(i)
                per_paper[source] += 1
            if len(chosen) == TOP_K:
                break
        return self.show(chosen)

    def get_section(self, passage: int) -> str:
        if not 0 <= passage < len(self.passages):
            return "No passage has that number."
        source = self.passages[passage][0]
        return self.show([i for i in range(passage - AROUND, passage + AROUND + 1)
                          if 0 <= i < len(self.passages) and self.passages[i][0] == source])

    def get_document(self, paper: str) -> str:
        if paper not in self.papers:
            return f"Unknown paper. Choose from {self.papers}"
        if self.documents_read:
            return "A whole paper has already been read for this question. Use search or get_section."
        self.documents_read += 1
        ids = [i for i, (source, _) in enumerate(self.passages) if source == paper]
        self.seen.update(ids)
        return (llm.ROOT / "data/text" / f"{paper}.txt").read_text()

    def tools(self) -> list[dict]:
        def tool(name, description, properties, required):
            return {"type": "function", "function": {
                "name": name, "description": description,
                "parameters": {"type": "object", "properties": properties, "required": required}}}
        paper = {"type": "string", "enum": self.papers}
        return [
            tool("search", f"Find up to {TOP_K} passages matching a query by keywords and meaning, at most "
                 f"{PER_PAPER} from each paper.", {
                     "query": {"type": "string"}, "paper": {**paper, "description": "Search only this paper."},
                 }, ["query"]),
            tool("get_section", "Read the passages around one already found, for example when a table, list "
                 "or argument is cut off.", {"passage": {"type": "integer"}}, ["passage"]),
            tool("get_document", "Read a whole paper. It is long, and only one can be read per question: use "
                 "it only when the question needs most of one paper.", {"paper": paper}, ["paper"]),
        ]

    def call(self, name: str, arguments: str) -> str:
        actions = {"search": self.search, "get_section": self.get_section, "get_document": self.get_document}
        try:
            return actions[name](**json.loads(arguments))
        except (KeyError, TypeError, ValueError) as error:
            return f"That call did not work: {error}"


def ask(question: str, steps: int) -> None:
    library = Library()
    messages = [
        {"role": "system", "content":
            f"You answer questions about these papers: {', '.join(library.papers)}. Look things up with "
            "the tools; do not answer from memory. If a question covers several papers, search each one. "
            "Search results are excerpts: when one is cut off or lacks its context, read its section. "
            "If a search misses, try different words. Once you have enough, answer using only what you "
            "read, citing the paper names in brackets. If it does not contain the answer, say so."},
        {"role": "user", "content": question}]
    for step in range(steps + 1):
        last = step == steps
        if last:
            messages.append({"role": "user", "content": "That was the last search. Answer now with what you have."})
        reply = llm.chat_client.chat.completions.create(
            model=llm.MODEL, max_tokens=llm.ANSWER_TOKENS, messages=messages, tools=library.tools(),
            tool_choice="none" if last else "auto", **llm.EXTRA).choices[0].message
        if not reply.tool_calls:
            break
        messages.append({"role": "assistant", "content": reply.content or None,
                         "tool_calls": [c.model_dump(include={"id", "type", "function"}) for c in reply.tool_calls]})
        for call in reply.tool_calls:
            print(f"Step {step + 1}: {call.function.name} {call.function.arguments}")
            messages.append({"role": "tool", "tool_call_id": call.id,
                             "content": library.call(call.function.name, call.function.arguments)})
    print(f"Read {len(library.seen)} passages")
    print("\nAnswer:\n" + (reply.content or "").strip())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("index")
    query = commands.add_parser("ask")
    query.add_argument("question", nargs="+")
    query.add_argument("--steps", type=int, default=6, help="most rounds of tool calls")
    args = parser.parse_args()
    if args.command == "index":
        vectors.build()
    elif args.steps < 0:
        parser.error("--steps cannot be negative")
    else:
        ask(" ".join(args.question), args.steps)


if __name__ == "__main__":
    main()
