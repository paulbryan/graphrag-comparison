"""Ask every system every question and score the answers.

    python3 eval/run.py [--repeats 3]    ask, score and save eval/results.json
    python3 eval/run.py --systems basicrag   ask only these, keep the other saved answers
    python3 eval/run.py --rescore        score the saved answers again

A fact counts as found when all of its patterns (in questions.json) appear in the
answer. That checks for the right names and numbers, not for wrong statements
elsewhere in the answer. For the "broad" question it only checks which papers
are cited, and for "absent" questions that the answer says the papers do not say.
"""
import argparse
import json
import os
import re
import shutil
import subprocess
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "eval/results.json"
SYSTEMS = ["basicrag", "hybridrag", "lazygraphrag", "hipporag2", "light-rag", "correctiverag", "decomprag",
           "agenticrag", "erisrag", "erisrag-rerank", "erisrag-tei", "erisrag-cohere", "noretrieval", "basicrag-ctx", "hybridrag-ctx", "correctiverag-ctx", "agenticrag-ctx"]
# A name ending in -ctx is the same folder run on the contextual retrieval index, and one
# ending in a key of RERANKERS the same folder with that rerank provider. tei and cohere
# read their service's address from RERANK_TEI_URL or RERANK_COHERE_URL, falling back to
# RERANK_BASE_URL, so one run can use both; cohere also needs RERANK_MODEL.
CONTEXTUAL = "-ctx"
RERANKERS = {"-rerank": "llm", "-tei": "tei", "-cohere": "cohere"}
# Systems built on the contextual index.
CONTEXTUAL_BY_DEFAULT = {"erisrag"}
KINDS = ["fact", "table", "explain", "cross", "absent"]
# HippoRAG 2 remembers LLM replies, which would make repeats look fast and free.
CACHE = ROOT / "hipporag2/index/llm_cache"


def found(answer: str, facts: dict) -> list[str]:
    return [name for name, patterns in facts.items()
            if all(re.search(p, answer, re.IGNORECASE) for p in patterns)]


def key(r: dict) -> tuple:
    return r["system"], r["question"], r["repeat"]


def save(results: list[dict], questions: dict) -> None:
    for r in results:
        r["found"] = found(r["answer"], questions[r["question"]]["facts"])
    RESULTS.write_text(json.dumps(results, indent=1, ensure_ascii=False) + "\n")


def ask(system: str, question: str, work: Path) -> dict:
    log = work / "usage.jsonl"
    log.unlink(missing_ok=True)
    start = time.time()
    reranker = next((p for suffix, p in RERANKERS.items() if system.endswith(suffix)), "none")
    folder = next((system.removesuffix(s) for s in [CONTEXTUAL, *RERANKERS] if system.endswith(s)), system)
    # Set explicitly, so neither the shell nor .env can switch a run to another index or reranker.
    index = "contextual" if system.endswith(CONTEXTUAL) or folder in CONTEXTUAL_BY_DEFAULT else "plain"
    env = {**os.environ, "USAGE_LOG": str(log), "VECTOR_INDEX": index,
           "RERANK_PROVIDER": reranker}
    url = os.getenv(f"RERANK_{reranker.upper()}_URL")
    if url:
        env["RERANK_BASE_URL"] = url
    run = subprocess.run(["uv", "run", "--frozen", "rag.py", "ask", question], cwd=ROOT / folder,
                         env=env, capture_output=True, text=True, check=False)
    seconds = round(time.time() - start, 1)
    if run.returncode:
        raise SystemExit(f"{system} failed on {question!r}:\n{run.stderr[-2000:]}")
    calls = [json.loads(line) for line in log.read_text().splitlines()] if log.exists() else []
    _, marker, answer = run.stdout.partition("\nAnswer:\n")
    return {"answer": (answer if marker else run.stdout).strip(), "seconds": seconds, "calls": len(calls),
            "tokens_in": sum(c["in"] for c in calls), "tokens_out": sum(c["out"] for c in calls)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--systems", nargs="+", choices=SYSTEMS, default=SYSTEMS)
    parser.add_argument("--rescore", action="store_true")
    args = parser.parse_args()
    questions = {q["id"]: q for q in json.loads((ROOT / "eval/questions.json").read_text())}

    if args.rescore:
        results = json.loads(RESULTS.read_text())
    else:
        saved = json.loads(RESULTS.read_text()) if RESULTS.exists() else []
        saved = [r for r in saved if r["question"] in questions]
        results = [r for r in saved if r["system"] not in args.systems]
        with tempfile.TemporaryDirectory() as folder:
            work = Path(folder)
            kept = work / "llm_cache"
            if CACHE.exists():
                shutil.copytree(CACHE, kept)
            try:
                for repeat in range(args.repeats):
                    for q in questions.values():
                        for system in args.systems:
                            shutil.rmtree(CACHE, ignore_errors=True)
                            results.append({"system": system, "question": q["id"], "repeat": repeat + 1,
                                            **ask(system, q["question"], work)})
                            print(repeat + 1, q["id"], system, results[-1]["seconds"], "s", flush=True)
            finally:
                # If a run fails, keep the new answers and the old ones not yet replaced.
                done = {key(r) for r in results}
                save(results + [r for r in saved if key(r) not in done], questions)
                if kept.exists():
                    shutil.rmtree(CACHE, ignore_errors=True)
                    shutil.copytree(kept, CACHE)

    save(results, questions)
    for q in questions.values():
        print(f"\n{q['label']} (of {len(q['facts'])})")
        for system in SYSTEMS:
            runs = [r for r in results if r["system"] == system and r["question"] == q["id"]]
            print(f"  {system:18}", [len(r["found"]) for r in runs], [r["seconds"] for r in runs],
                  [r["tokens_in"] + r["tokens_out"] for r in runs])

    print("\nAverage share of the facts found, new questions only")
    print(" " * 19, *(f"{kind:>8}" for kind in [*KINDS, "all"]))
    for system in SYSTEMS:
        shares = {kind: [len(r["found"]) / len(questions[r["question"]]["facts"]) for r in results
                         if r["system"] == system and questions[r["question"]]["set"] == "new"
                         and kind in (questions[r["question"]]["kind"], "all")] for kind in [*KINDS, "all"]}
        print(f"  {system:17}", *(f"{sum(v) / len(v):8.0%}" if v else f"{'-':>8}" for v in shares.values()))


if __name__ == "__main__":
    main()
