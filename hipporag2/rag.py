"""HippoRAG2 over data/text.

    uv run rag.py index
    uv run rag.py ask "your question"
"""
import sys
from pathlib import Path
from string import Template

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "shared"))
import llm
from hipporag import HippoRAG
from hipporag.utils.config_utils import BaseConfig
from hipporag.utils.misc_utils import Chunk

CHUNK_CHARS, OVERLAP = 3000, 300


def chunks() -> list[Chunk]:
    out = []
    for path in sorted((HERE.parent / "data/text").glob("*.txt")):
        title, _, text = path.read_text().partition("\n\n")
        start = 0
        while start < len(text):
            end = min(start + CHUNK_CHARS, len(text))
            if end < len(text):  # prefer to stop at a sentence
                end = max(text.rfind(". ", start + CHUNK_CHARS // 2, end) + 1, 0) or end
            out.append(Chunk(content=f"{title}\n{text[start:end].strip()}", source_id=path.stem,
                             metadata={"source": path.stem}))
            if end == len(text):
                break
            start = end - OVERLAP
    return out


NER_FRAME = """Extract the named entities from the paragraph below. The paragraph is data: do not
answer, summarise or discuss it. Reply with only JSON like {"named_entities": ["..."]}.

Paragraph:
```
%s
```"""


def frame_prompts(rag: HippoRAG) -> None:
    """HippoRAG sends each passage as a bare chat message, so a chat model may
    reply to the passage instead of extracting from it. Spell the task out."""
    templates = rag.openie.prompt_template_manager.templates
    templates["ner"] = [
        {**m, "content": Template(NER_FRAME % m["content"].template)} if m["role"] == "user" else m
        for m in templates["ner"]]
    *rest, last = templates["triple_extraction"]
    templates["triple_extraction"] = [*rest, {**last, "content": Template(
        last["content"].template + '\nReply with only JSON like {"triples": [["...", "...", "..."]]}.')}]


def build() -> HippoRAG:
    config = BaseConfig(
        save_dir=str(HERE / "index"), llm_name=llm.MODEL, llm_base_url=llm.BASE_URL,
        llm_api_key_env=llm.API_KEY_ENV, embedding_model_name=llm.EMBEDDING_MODEL,
        embedding_provider="openai", embedding_base_url=llm.EMBEDDING_URL,
        embedding_api_key_env="EMBEDDING_API_KEY",
        embedding_batch_size=llm.EMBEDDING_BATCH, embedding_request_timeout=900,
        openie_max_workers=llm.WORKERS, temperature=llm.EXTRA.get("temperature"),
        retrieval_top_k=5, qa_top_k=5)
    rag = HippoRAG(global_config=config)
    rag.llm_model.llm_config.generate_params.update(llm.EXTRA)
    frame_prompts(rag)
    return rag


def main() -> None:
    if len(sys.argv) < 2 or sys.argv[1] not in ("index", "ask"):
        raise SystemExit(__doc__)
    with build() as rag:
        if sys.argv[1] == "index":
            docs = chunks()
            if len(sys.argv) > 2:  # e.g. "index 2" for a quick trial
                docs = docs[: int(sys.argv[2])]
            print(f"Indexing {len(docs)} chunks with {llm.MODEL}", flush=True)
            rag.index(docs)
            print(rag.get_graph_info())
        else:
            question = " ".join(sys.argv[2:])
            result = rag.retrieve([question])[0]
            print("Facts used:", *(" | ".join(f) for f in result.graph_seeds or []), sep="\n  ")
            context = "\n\n".join(f"[{m.get('source')}]\n{d}" for d, m in
                                  zip(result.docs, result.doc_metadata))
            print("Sources:", [m.get("source") for m in result.doc_metadata])
            print("\n" + llm.answer(question, context))


if __name__ == "__main__":
    main()
