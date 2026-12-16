"""Turn data/pdfs/*.pdf into cleaned text in data/text/. Both systems index this text.

The bibliography is dropped by default (it fills a graph with author names);
pass --keep-references to keep it. Appendices are always kept.
"""
import re
import sys
from pathlib import Path

from pypdf import PdfReader

ROOT = Path(__file__).resolve().parent.parent
# PDF name: (title used inside the text, short name used for the text file)
# The short name is how answers cite a paper. Others fall back to the PDF name.
PAPERS = {
    "2506.05690v3": ("When to use Graphs in RAG (GraphRAG-Bench)", "GraphRAG-Bench paper"),
    "2603.29875v3": ("UnWeaving the knots of GraphRAG (UnWeaver)", "UnWeaver paper"),
    "2606.25656v1": ("Is GraphRAG Needed? From Basic RAG to Graph-/Agentic Solutions",
                     "Is GraphRAG Needed paper"),
}


def clean(text: str, keep_references: bool) -> str:
    if not keep_references:
        # From the "References" heading to the start of the appendix (or the end).
        text = re.sub(
            r"\n(?:REFERENCES|References)\n.*?(?=\n(?:Appendix|A [A-Z][a-zA-Z]+ [A-Za-z ]+)\n|\Z)",
            "\n", text, count=1, flags=re.DOTALL)
    text = re.sub(r"(\w)-\n(?=[a-z])", r"\1", text)              # re-join split words
    text = re.sub(r"\n(?:Published as a conference paper.*|\d{1,2}|arXiv:\S+ .*)(?=\n)", "", text)
    text = re.sub(r"(?<=[^\n.:])\n(?=\S)", " ", text)             # unwrap lines
    return re.sub(r"[ \t]+", " ", text).strip()


def main() -> None:
    keep = "--keep-references" in sys.argv
    out = ROOT / "data/text"
    out.mkdir(parents=True, exist_ok=True)
    for old in out.glob("*.txt"):
        old.unlink()
    for pdf in sorted((ROOT / "data/pdfs").glob("*.pdf")):
        raw = "\n".join(page.extract_text() or "" for page in PdfReader(pdf).pages)
        raw = raw.encode("utf-8", "ignore").decode()
        text = clean(raw, keep)
        title, name = PAPERS.get(pdf.stem, (pdf.stem, pdf.stem))
        (out / f"{name}.txt").write_text(f"{title}\n\n{text}\n")
        print(f"{pdf.name}: {len(raw):,} -> {len(text):,} characters")


if __name__ == "__main__":
    main()
