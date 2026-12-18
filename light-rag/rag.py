"""LightRAG over data/text: a graph of entities and relations, searched two ways.

    uv run rag.py index
    uv run rag.py ask "your question"

While indexing, an LLM extracts entities and relations from each passage. To answer,
an LLM picks specific and broad keywords from the question; LightRAG matches them
to entities and relations, and adds the passages they came from and the passages
closest to the question ("mix" mode). The answer is then written by the same prompt
as the other systems.
"""
import argparse
import asyncio
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "shared"))
import llm
from chunks import passages
from lightrag import LightRAG, QueryParam
from lightrag.utils import EmbeddingFunc

INDEX = Path(__file__).resolve().parent / "index"
# Settings LightRAG may pass that the chat endpoint does not take.
DROP = {"hashing_kv", "stream", "enable_cot", "token_tracker", "response_format", "timeout", "image_inputs"}


async def complete(prompt: str, system_prompt: str | None = None, history_messages: list | None = None,
                   keyword_extraction: bool = False, **kwargs) -> str:
    messages = [{"role": "system", "content": system_prompt}] if system_prompt else []
    messages += [*(history_messages or []), {"role": "user", "content": prompt}]
    options = {k: v for k, v in kwargs.items() if k not in DROP}
    options.setdefault("max_tokens", 4000)
    # The shared client is synchronous, so its token log counts these calls too.
    reply = await asyncio.to_thread(llm.chat_client.chat.completions.create,
                                    model=llm.MODEL, messages=messages, **options, **llm.EXTRA)
    return reply.choices[0].message.content or ""


async def embed(texts: list[str], **_) -> np.ndarray:
    vectors = []
    for start in range(0, len(texts), llm.EMBEDDING_BATCH):
        reply = await asyncio.to_thread(llm.embed_client.embeddings.create, model=llm.EMBEDDING_MODEL,
                                        input=texts[start:start + llm.EMBEDDING_BATCH], encoding_format="float")
        vectors += [item.embedding for item in reply.data]
    return np.array(vectors, dtype=np.float32)


async def open_index() -> LightRAG:
    INDEX.mkdir(exist_ok=True)
    rag = LightRAG(
        working_dir=str(INDEX), llm_model_func=complete, llm_model_name=llm.MODEL,
        llm_model_max_async=llm.WORKERS, enable_llm_cache=False,  # repeated questions are asked afresh
        default_embedding_timeout=600,  # Ollama on a CPU can take more than the default 60 s
        embedding_func=EmbeddingFunc(embedding_dim=int(llm.os.environ["EMBEDDING_DIM"]), func=embed,
                                     max_token_size=8192, model_name=llm.EMBEDDING_MODEL))
    await rag.initialize_storages()
    return rag


async def index() -> None:
    rag = await open_index()
    found = passages()  # the same passages as basic RAG; each is short enough to stay whole
    await rag.ainsert([text for _, text in found], ids=[f"passage-{i}" for i in range(len(found))],
                      # LightRAG skips a document whose file name it has seen, so each needs its own.
                      file_paths=[f"{source}, passage {i}" for i, (source, _) in enumerate(found)])
    await rag.finalize_storages()


def name_sources(context: str) -> str:
    """Label each passage with its paper, as the other systems do, in place of a number
    that points into a list of sources at the end, which is then dropped."""
    papers = dict(re.findall(r"^\[(\d+)\] (.+?), passage \d+$", context, re.MULTILINE))
    context = re.sub(r'"reference_id": "(\d+)"', lambda m: f'"source": "{papers.get(m[1], m[1])}"', context)
    context = context.replace("Each entry has a reference_id refer to the `Reference Document List`", "Each entry names its paper")
    return context.split("\nReference Document List", 1)[0].rstrip() + "\n"


async def ask(question: str) -> None:
    rag = await open_index()
    context = await rag.aquery(question, QueryParam(mode="mix", only_need_context=True, enable_rerank=False))
    await rag.finalize_storages()
    print("\nAnswer:\n" + llm.answer(question, name_sources(context)))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("index")
    commands.add_parser("ask").add_argument("question", nargs="+")
    args = parser.parse_args()
    asyncio.run(index() if args.command == "index" else ask(" ".join(args.question)))


if __name__ == "__main__":
    main()
