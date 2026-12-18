"""Split data/text into overlapping passages. Used by hipporag2, lightrag and the systems in shared/vectors.py."""
from pathlib import Path

TEXT = Path(__file__).resolve().parent.parent / "data/text"
CHUNK_CHARS, OVERLAP = 3000, 300


def passages() -> list[tuple[str, str]]:
    """Return (source name, text) pairs. Each text starts with the paper's title."""
    out = []
    for path in sorted(TEXT.glob("*.txt")):
        title, _, text = path.read_text().partition("\n\n")
        start = 0
        while start < len(text):
            end = min(start + CHUNK_CHARS, len(text))
            if end < len(text):  # prefer to stop at a sentence
                end = max(text.rfind(". ", start + CHUNK_CHARS // 2, end) + 1, 0) or end
            out.append((path.stem, f"{title}\n{text[start:end].strip()}"))
            if end == len(text):
                break
            start = end - OVERLAP
    return out
