"""LazyGraphRAG-style query over the index built by Microsoft's graphrag package.

    uv run rag.py index
    uv run rag.py ask "your question" [--budget 40]

Microsoft has not released LazyGraphRAG. Its graphrag package builds the index
(noun-phrase graph and communities, no LLM); the query below is our own version
of the approach Microsoft described:

  1. expand the question with subqueries
  2. rank chunks by similarity to all of them, and communities by their best chunks
  3. have the LLM judge chunks for relevance until the budget is spent: the most
     similar ones first, then the best communities, leaving a community after
     several misses in a row
  4. extract claims from the relevant chunks, grouped by community
  5. answer from those claims
"""
import argparse
import json
import re
import subprocess
import sys
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "shared"))
import llm

TOP_CHUNKS = 10       # a community is ranked by how its chunks place in this list
MISSES_TO_SKIP = 3    # consecutive irrelevant chunks before leaving a community
BATCH = 3             # chunks judged per community visit
MAX_GROUP_CHARS = 9000


def index() -> None:
    subprocess.run(["graphrag", "index", "--root", str(HERE), "--method", "fast",
                    "--skip-validation"], check=True)


def load():
    out = HERE / "output"
    units = pd.read_parquet(out / "text_units.parquet").set_index("id")
    docs = pd.read_parquet(out / "documents.parquet").set_index("id")
    units["source"] = units["document_id"].map(docs["title"])
    communities = pd.read_parquet(out / "communities.parquet").set_index("community")
    return units, communities


def subqueries(question: str) -> list[str]:
    reply = llm.chat(
        "Break this question into at most 3 short standalone search queries. If it is already "
        f"simple, return just one. Reply with only a JSON list of strings.\n\nQuestion: {question}", 200)
    try:
        found = json.loads(re.search(r"\[.*\]", reply, re.DOTALL).group())
        found = [q for q in found if isinstance(q, str) and q.strip()][:3]
    except (AttributeError, json.JSONDecodeError):
        found = []
    return found or [question]


def rank_chunks(queries: list[str]) -> list[str]:
    """Rank every chunk by its best position across the queries."""
    import lancedb
    table = lancedb.connect(HERE / "output/lancedb").open_table("text_unit_text")
    best: dict[str, tuple[int, int]] = {}
    for q, query in enumerate(queries):
        rows = table.search(llm.embed(query)).limit(table.count_rows()).to_list()
        for position, row in enumerate(rows):
            best[row["id"]] = min(best.get(row["id"], (position, q)), (position, q))
    return sorted(best, key=best.get)


def is_relevant(query: str, text: str) -> bool:
    reply = llm.chat(f"Does this passage contain information that helps answer the question? "
                     f"Reply with only yes or no.\n\nQuestion: {query}\n\nPassage: {text}", 10)
    return reply.lower().lstrip("*\"' ").startswith("yes")


def search(question: str, queries: list[str], budget: int, units, communities, pool) -> tuple[list[str], int]:
    """Best-first over chunks, breadth-first over communities."""
    ranked = rank_chunks(queries)
    place = {c: i for i, c in enumerate(ranked)}
    judged: dict[str, bool] = {}

    def judge(ids: list[str]) -> list[bool]:
        ids = ids[: budget - len(judged)]
        result = list(pool.map(lambda c: is_relevant(
            question, f"[{units.at[c, 'source']}] {units.at[c, 'text']}"), ids))
        judged.update(zip(ids, result))
        return result

    members = {c: sorted((u for u in row.text_unit_ids if u in place), key=place.get)
               for c, row in communities.iterrows()}

    def order(ids):  # most top-ranked chunks first, then best single chunk
        ids = [c for c in ids if members.get(c)]
        return sorted(ids, key=lambda c: (-sum(place[u] < TOP_CHUNKS for u in members[c]),
                                          place[members[c][0]]))

    judge(ranked[:TOP_CHUNKS])
    frontier = order(communities.index[communities["level"] == 0])
    misses: dict[int, int] = defaultdict(int)
    while frontier and len(judged) < budget:
        deeper = []
        for community in frontier:
            if len(judged) >= budget:
                break
            batch = [u for u in members[community] if u not in judged][:BATCH]
            for hit in judge(batch):
                misses[community] = 0 if hit else misses[community] + 1
            if misses[community] < MISSES_TO_SKIP:
                deeper += [int(c) for c in communities.at[community, "children"] if int(c) in members]
                if len(batch) == BATCH:
                    deeper.append(community)  # it still has untested chunks
        frontier = order(dict.fromkeys(deeper))
    return [c for c in sorted(judged, key=place.get) if judged[c]], len(judged)


def claims(query: str, chunk_ids: list[str], units, communities, pool) -> str:
    """Group relevant chunks by their smallest community and pull out claims."""
    home = {}
    for community, row in communities.sort_values("level").iterrows():
        for unit in row.text_unit_ids:
            home[unit] = community
    groups, sizes = defaultdict(list), defaultdict(int)
    for unit in chunk_ids:
        key = (home.get(unit, -1), 0)
        while sizes[key] > MAX_GROUP_CHARS:
            key = (key[0], key[1] + 1)
        passage = f"[{units.at[unit, 'source']}] {units.at[unit, 'text']}"
        groups[key].append(passage)
        sizes[key] += len(passage)

    def extract(passages):
        return llm.chat(
            "List the facts in these passages that help answer the question, one per line, each "
            "ending with its source file name in brackets. Keep exact names and numbers. Add "
            f"nothing else.\n\nQuestion: {query}\n\nPassages:\n" + "\n\n".join(passages), 600)
    return "\n".join(pool.map(extract, groups.values()))


def ask(question: str, budget: int) -> None:
    units, communities = load()
    queries = list(dict.fromkeys([question, *subqueries(question)]))
    print("Searching for:", queries)
    with ThreadPoolExecutor(llm.WORKERS) as pool:
        relevant, tested = search(question, queries, budget, units, communities, pool)
        print(f"{len(relevant)} of {tested} chunks tested were relevant:",
              units.loc[relevant, "source"].value_counts().to_dict())
        facts = claims(question, relevant, units, communities, pool) if relevant else ""
    print("\nAnswer:\n" + (llm.answer(question, facts) if facts else "Nothing relevant was found."))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("index")
    query = commands.add_parser("ask")
    query.add_argument("question", nargs="+")
    query.add_argument("--budget", type=int, default=40, help="most chunks the LLM will judge")
    args = parser.parse_args()
    if args.command == "index":
        index()
    else:
        ask(" ".join(args.question), args.budget)


if __name__ == "__main__":
    main()
