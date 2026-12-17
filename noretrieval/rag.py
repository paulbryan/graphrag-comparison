"""No retrieval: give the LLM every paper in data/text with every question.

    uv run rag.py ask "your question"

There is nothing to index. It only works while all the text fits in the model's
context window.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "shared"))
import llm
from chunks import TEXT


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    query = parser.add_subparsers(dest="command", required=True).add_parser("ask")
    query.add_argument("question", nargs="+")
    args = parser.parse_args()
    papers = sorted(TEXT.glob("*.txt"))
    if not papers:
        raise SystemExit(f"No text in {TEXT}. Run shared/prepare_text.py first (see the README).")
    context = "\n\n".join(f"[{path.stem}]\n{path.read_text()}" for path in papers)
    print("\nAnswer:\n" + llm.answer(" ".join(args.question), context))


if __name__ == "__main__":
    main()
