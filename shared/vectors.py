"""A plain vector index of the passages, shared by basic, hybrid, corrective,
decomposition and agentic RAG.

Set VECTOR_INDEX=contextual to use contextual retrieval instead: before embedding,
an LLM writes a short note placing each passage in its paper, and the note is
searched along with the passage. The LLM answering still sees only the passage.
"""
import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import llm
import numpy as np
from chunks import passages

KIND = os.getenv("VECTOR_INDEX", "plain")
if KIND not in ("plain", "contextual"):
    raise SystemExit(f"VECTOR_INDEX must be 'plain' or 'contextual', not {KIND!r}")
DATA = Path(__file__).resolve().parent.parent / "data"
INDEX = DATA / ("vectors" if KIND == "plain" else "vectors-contextual")


def unit(vectors) -> np.ndarray:
    vectors = np.array(vectors, dtype=np.float32)
    return vectors / np.linalg.norm(vectors, axis=-1, keepdims=True)


def situate(paper: str, passage: str) -> str:
    """Anthropic's contextual retrieval prompt: a note placing the passage in its paper."""
    return llm.chat(
        f"<document>\n{paper}\n</document>\nHere is the chunk we want to situate within the whole document\n"
        f"<chunk>\n{passage}\n</chunk>\nPlease give a short succinct context to situate this chunk within the "
        "overall document for the purposes of improving search retrieval of the chunk. Answer only with the "
        "succinct context and nothing else.", 200)


def build() -> None:
    found = passages()
    notes = [""] * len(found)
    if KIND == "contextual":
        papers = {path.stem: path.read_text() for path in (DATA / "text").glob("*.txt")}
        with ThreadPoolExecutor(llm.WORKERS) as pool:
            jobs = [pool.submit(situate, papers[source], text) for source, text in found]
            for i, job in enumerate(jobs):
                notes[i] = job.result()
                print(f"\rWrote {i + 1}/{len(found)} notes", end="", flush=True)
        print()
    vectors = []
    for i, ((_, text), note) in enumerate(zip(found, notes), 1):
        vectors.append(llm.embed(f"{note}\n\n{text}" if note else text))
        print(f"\rEmbedded {i}/{len(found)} passages", end="", flush=True)
    INDEX.mkdir(parents=True, exist_ok=True)
    np.save(INDEX / "vectors.npy", unit(vectors))
    (INDEX / "passages.json").write_text(json.dumps(found))
    if KIND == "contextual":
        (INDEX / "notes.json").write_text(json.dumps(notes, indent=1))
    print()


class VectorIndex:
    def __init__(self) -> None:
        if not (INDEX / "vectors.npy").exists():
            raise SystemExit(f"No {KIND} index yet. Run: VECTOR_INDEX={KIND} uv run rag.py index")
        self.vectors = np.load(INDEX / "vectors.npy")
        self.passages = json.loads((INDEX / "passages.json").read_text())
        notes = json.loads((INDEX / "notes.json").read_text()) if KIND == "contextual" else None
        # What keyword search matches against: the passage, with its note if there is one.
        self.search_texts = [f"{n}\n\n{t}" for n, (_, t) in zip(notes, self.passages)] if notes \
            else [t for _, t in self.passages]

    def rank(self, query: str) -> list[int]:
        """Every passage number, closest in meaning to the query first."""
        return [int(i) for i in np.argsort(-(self.vectors @ unit(llm.embed(query))))]
