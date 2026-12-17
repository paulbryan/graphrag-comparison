"""Corrective RAG over data/text, built with LangGraph.

    uv run rag.py index
    uv run rag.py ask "your question" [--retries 2]

Every search is checked before it is used. The LLM keeps the passages that help and
says what is still missing. If something is, it rewrites the search and tries again:

  search -> grade -> answer
    ^         |
    +- rewrite (while something is missing and there are retries left)

The published method (CRAG) searches the web when its own documents fall short. This
searches the same papers again, so it sees nothing the other systems cannot.
"""
import argparse
import json
import operator
import re
import sys
from pathlib import Path
from typing import Annotated, TypedDict

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "shared"))
import llm
from langgraph.graph import END, START, StateGraph
from vectors import VectorIndex, build

TOP_K = 5


class State(TypedDict):
    question: str
    retries: int
    searches: Annotated[list[str], operator.add]  # every search so far, newest last
    read: Annotated[list[int], operator.add]  # every passage graded so far
    kept: Annotated[list[int], operator.add]  # the ones that help
    batch: list[int]  # results of the newest search
    missing: str  # what the kept passages do not cover, empty if nothing
    answer: str


def parse_grade(reply: str, count: int) -> tuple[list[int], str]:
    """Positions (from 0) worth keeping, and what is missing. Keeps all if unreadable."""
    try:
        grade = json.loads(re.search(r"\{.*\}", reply, re.DOTALL).group())
        useful = [int(n) - 1 for n in grade["useful"]]
        missing = str(grade.get("missing") or "").strip()
    except (AttributeError, KeyError, TypeError, ValueError):
        print("Could not read the grade, so every passage was kept.")
        return list(range(count)), ""
    return [n for n in dict.fromkeys(useful) if 0 <= n < count], missing


def make_graph(index: VectorIndex):
    def show(ids: list[int]) -> str:
        return "\n\n".join(f"[{index.passages[i][0]}]\n{index.passages[i][1]}" for i in ids)

    def search(state: State) -> dict:
        ranked = index.rank(state["searches"][-1])
        return {"batch": [i for i in ranked if i not in state["read"]][:TOP_K]}

    def grade(state: State) -> dict:
        batch = state["batch"]
        new = "\n\n".join(f"<passage number={n}>\n{show([i])}\n</passage>" for n, i in enumerate(batch, 1))
        reply = llm.chat(
            f"# Passages already kept\n{show(state['kept']) or 'None'}\n\n# New passages\n{new}\n\n"
            f"# Question\n{state['question']}\n\nGrade the new passages. Which contain information that helps "
            "answer the question? Then, taking those and the passages already kept together, what does the "
            "question ask for that they do not contain? Reply with only JSON, such as "
            '{"useful": [1, 4], "missing": "the date of the trial"}. Use [] if none help and "" if '
            "nothing is missing.", 300)
        useful, missing = parse_grade(reply, len(batch))
        print(f"Search {len(state['searches'])}: {state['searches'][-1]}\n"
              f"  kept {len(useful)} of {len(batch)}, missing: {missing or 'nothing'}")
        return {"read": batch, "kept": [batch[n] for n in useful], "missing": missing}

    def rewrite(state: State) -> dict:
        papers = ", ".join(sorted({source for source, _ in index.passages}))
        tried = "\n".join(f"- {s}" for s in state["searches"])
        reply = llm.chat(
            f"A search of these papers has not yet found everything needed: {papers}.\n\n"
            f"# Question\n{state['question']}\n\n# Still missing\n{state['missing']}\n\n# Searches tried\n{tried}\n\n"
            "Write one new search that would find the missing part. It is matched by meaning against "
            "passages from the papers. Use at most 20 words, and reply with only the search.", 100)
        return {"searches": [reply or state["missing"]]}

    def answer(state: State) -> dict:
        return {"answer": llm.answer(
            state["question"], show(state["kept"]) or "No passage in the papers was relevant.")}

    def after_grade(state: State) -> str:
        again = state["missing"] and len(state["searches"]) <= state["retries"]
        return "rewrite" if again else "answer"

    graph = StateGraph(State)
    for step in (search, grade, rewrite, answer):
        graph.add_node(step.__name__ + "_step", step)
    graph.add_edge(START, "search_step")
    graph.add_edge("search_step", "grade_step")
    graph.add_conditional_edges("grade_step", after_grade, {"rewrite": "rewrite_step", "answer": "answer_step"})
    graph.add_edge("rewrite_step", "search_step")
    graph.add_edge("answer_step", END)
    return graph.compile()


def ask(question: str, retries: int) -> None:
    index = VectorIndex()
    start = {"question": question, "retries": retries, "searches": [question], "read": [], "kept": []}
    # LangGraph stops after 25 steps by default. Each search takes at most three.
    final = make_graph(index).invoke(start, {"recursion_limit": 3 * retries + 10})
    print("Sources:", [index.passages[i][0] for i in final["kept"]])
    print("\nAnswer:\n" + final["answer"])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("index")
    query = commands.add_parser("ask")
    query.add_argument("question", nargs="+")
    query.add_argument("--retries", type=int, default=2, help="most times to rewrite the search and try again")
    args = parser.parse_args()
    if args.command == "index":
        build()
    elif args.retries < 0:
        parser.error("--retries cannot be negative")
    else:
        ask(" ".join(args.question), args.retries)


if __name__ == "__main__":
    main()
