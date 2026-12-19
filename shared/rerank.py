"""Rerank providers: reorder search candidates by how well they answer the query.

Chosen with RERANK_PROVIDER (default none):

  none     keep the search order
  llm      the chat model reads the candidates and lists the best (no extra setup)
  cohere   POST {RERANK_COHERE_URL or RERANK_BASE_URL}/rerank with {model, query, documents, top_n}, the format of
           Cohere, Jina, Voyage, vLLM and llama.cpp's server
  tei      POST {RERANK_TEI_URL or RERANK_BASE_URL}/rerank with {query, texts}, the format of Hugging Face's
           Text Embeddings Inference

cohere and tei read RERANK_API_KEY (sent as a bearer token). cohere also sends RERANK_MODEL;
TEI serves one model, chosen when its server starts.
RERANK_TIMEOUT is the most seconds to wait for a reply (default 600; a CPU can be slow).
Every provider returns positions into the list it was given, best first.
"""
import json
import os
import re
import urllib.request

import llm

PROVIDER = os.getenv("RERANK_PROVIDER", "none")
if PROVIDER not in ("none", "llm", "cohere", "tei"):
    raise SystemExit(f"RERANK_PROVIDER must be none, llm, cohere or tei, not {PROVIDER!r}")


def picks(reply: str, count: int) -> list[int]:
    """Positions (from 0) in the last JSON list of the reply, then the rest in their old order."""
    lists = re.findall(r"\[[\d,\s]*\d[\d,\s]*\]", reply)
    numbers = [int(n) - 1 for n in re.findall(r"\d+", lists[-1])] if lists else []
    return list(dict.fromkeys([n for n in numbers if 0 <= n < count] + list(range(count))))


def by_llm(query: str, texts: list[str], top: int) -> list[int]:
    passages = "\n\n".join(f"<passage number={n}>\n{text}\n</passage>" for n, text in enumerate(texts, 1))
    return picks(llm.chat(
        f"{passages}\n\n# Query\n{query}\n\nWhich {top} passages above are most useful for the query? "
        "Reply with only a JSON list of their numbers, best first, such as [3, 1].", 300), len(texts))


def by_http(query: str, texts: list[str], top: int) -> list[int]:
    # A provider's own address wins, so one .env can point tei and cohere at different services.
    base = os.getenv(f"RERANK_{PROVIDER.upper()}_URL") or os.getenv("RERANK_BASE_URL")
    if not base:
        raise SystemExit(f"RERANK_PROVIDER={PROVIDER} needs RERANK_{PROVIDER.upper()}_URL or RERANK_BASE_URL")
    body = {"query": query, "texts": texts} if PROVIDER == "tei" else \
        {"model": os.getenv("RERANK_MODEL", ""), "query": query, "documents": texts, "top_n": len(texts)}
    headers = {"Content-Type": "application/json"}
    if os.getenv("RERANK_API_KEY"):
        headers["Authorization"] = f"Bearer {os.environ['RERANK_API_KEY']}"
    request = urllib.request.Request(base.rstrip("/") + "/rerank", json.dumps(body).encode(), headers)
    with urllib.request.urlopen(request, timeout=float(os.getenv("RERANK_TIMEOUT", "600"))) as response:
        reply = json.load(response)
    rows = reply if PROVIDER == "tei" else reply["results"]
    ranked = [row["index"] for row in sorted(rows, key=lambda r: -r.get("relevance_score", r.get("score", 0)))]
    return list(dict.fromkeys([i for i in ranked if 0 <= i < len(texts)] + list(range(len(texts)))))


def rerank(query: str, texts: list[str], top: int) -> list[int]:
    """Every position in texts, best first. top is how many the caller will keep."""
    if PROVIDER == "none" or len(texts) <= 1:
        return list(range(len(texts)))
    return (by_llm if PROVIDER == "llm" else by_http)(query, texts, top)
