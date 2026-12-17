"""A plain vector index of the passages. Used by every system that shares it: basicrag, hybridrag, correctiverag and agenticrag."""
import json
from pathlib import Path

import llm
import numpy as np
from chunks import passages

INDEX = Path(__file__).resolve().parent.parent / "data/vectors"


def unit(vectors) -> np.ndarray:
    vectors = np.array(vectors, dtype=np.float32)
    return vectors / np.linalg.norm(vectors, axis=-1, keepdims=True)


def build() -> None:
    found = passages()
    vectors = []
    for i, (_, text) in enumerate(found, 1):
        vectors.append(llm.embed(text))
        print(f"\rEmbedded {i}/{len(found)} passages", end="", flush=True)
    INDEX.mkdir(parents=True, exist_ok=True)
    np.save(INDEX / "vectors.npy", unit(vectors))
    (INDEX / "passages.json").write_text(json.dumps(found))
    print()


class VectorIndex:
    def __init__(self) -> None:
        if not (INDEX / "vectors.npy").exists():
            raise SystemExit("No index yet. Run: uv run rag.py index")
        self.vectors = np.load(INDEX / "vectors.npy")
        self.passages = json.loads((INDEX / "passages.json").read_text())

    def rank(self, query: str) -> list[int]:
        """Every passage number, closest in meaning to the query first."""
        return [int(i) for i in np.argsort(-(self.vectors @ unit(llm.embed(query))))]
