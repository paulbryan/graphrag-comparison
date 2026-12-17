"""Agentic RAG over data/text: plain vector search, with an LLM deciding what to look up.

    uv run rag.py index
    uv run rag.py ask "your question" [--steps 6]

There is no graph. The LLM gets two tools, reads what they return, and keeps
searching until it can answer or runs out of steps:

  search       passages most similar to a query, optionally from one paper
  read_around  the passages before and after one it has already found
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "shared"))
import llm
from chunks import passages

INDEX = HERE / "index"
TOP_K = 5


def index() -> None:
    found = passages()
    vectors = []
    for i, (_, text) in enumerate(found, 1):
        vectors.append(llm.embed(text))
        print(f"\rEmbedded {i}/{len(found)} passages", end="", flush=True)
    vectors = np.array(vectors, dtype=np.float32)
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
    INDEX.mkdir(exist_ok=True)
    np.save(INDEX / "vectors.npy", vectors)
    (INDEX / "passages.json").write_text(json.dumps(found))
    print()


class Library:
    """The index, the tools over it, and a record of what the agent has read."""

    def __init__(self) -> None:
        if not (INDEX / "vectors.npy").exists():
            raise SystemExit("No index yet. Run: uv run rag.py index")
        self.vectors = np.load(INDEX / "vectors.npy")
        self.passages = json.loads((INDEX / "passages.json").read_text())
        self.papers = sorted({source for source, _ in self.passages})
        self.seen: set[int] = set()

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
        vector = np.array(llm.embed(query), dtype=np.float32)
        scores = self.vectors @ (vector / np.linalg.norm(vector))
        ranked = [int(i) for i in np.argsort(-scores) if not paper or self.passages[i][0] == paper]
        return self.show(ranked[:TOP_K])

    def read_around(self, passage: int) -> str:
        if not 0 <= passage < len(self.passages):
            return "No passage has that number."
        source = self.passages[passage][0]
        return self.show([i for i in (passage - 1, passage + 1)
                          if 0 <= i < len(self.passages) and self.passages[i][0] == source])

    def tools(self) -> list[dict]:
        def tool(name, description, properties, required):
            return {"type": "function", "function": {
                "name": name, "description": description,
                "parameters": {"type": "object", "properties": properties, "required": required}}}
        return [
            tool("search", f"Find the {TOP_K} passages closest in meaning to a query.", {
                "query": {"type": "string"},
                "paper": {"type": "string", "enum": self.papers, "description": "Search only this paper."},
            }, ["query"]),
            tool("read_around", "Read the passages just before and after a passage, for example when a "
                 "table or explanation is cut off.", {"passage": {"type": "integer"}}, ["passage"]),
        ]

    def call(self, name: str, arguments: str) -> str:
        try:
            return {"search": self.search, "read_around": self.read_around}[name](**json.loads(arguments))
        except (KeyError, TypeError, ValueError) as error:
            return f"That call did not work: {error}"


def ask(question: str, steps: int) -> None:
    library = Library()
    messages = [
        {"role": "system", "content":
            f"You answer questions about these papers: {', '.join(library.papers)}. Look things up with "
            "the tools; do not answer from memory. If a question covers several papers, search each one. "
            "If a search misses, try different words. Once you have enough, answer using only the "
            "passages, citing the paper names in brackets. If they do not contain the answer, say so."},
        {"role": "user", "content": question}]
    for step in range(steps + 1):
        last = step == steps
        if last:
            messages.append({"role": "user", "content": "That was the last search. Answer now with what you have."})
        reply = llm.chat_client.chat.completions.create(
            model=llm.MODEL, max_tokens=1500, messages=messages, tools=library.tools(),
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
    query.add_argument("--steps", type=int, default=6, help="most rounds of searching")
    args = parser.parse_args()
    if args.command == "index":
        index()
    elif args.steps < 0:
        parser.error("--steps cannot be negative")
    else:
        ask(" ".join(args.question), args.steps)


if __name__ == "__main__":
    main()
