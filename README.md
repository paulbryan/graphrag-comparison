# GraphRAG comparison

Two graph-based RAG systems over the same three papers about GraphRAG, with
embeddings running locally in Ollama or from a cloud provider.

| Folder | What it is |
|---|---|
| `hipporag2/` | [HippoRAG 2](https://github.com/OSU-NLP-Group/HippoRAG), pinned to a commit. An LLM extracts facts while indexing. |
| `lazygraphrag/` | LazyGraphRAG-style. Microsoft's `graphrag` package builds a noun-phrase graph without an LLM. The query step is **our own version** of the approach Microsoft described, because LazyGraphRAG itself has not been released. |
| `shared/` | PDF text extraction and model settings used by both. |

## Findings

Four questions were put to both systems, using Claude Haiku 5.5 and `bge-m3`.
This is a smoke test, not a benchmark, and answers can vary between runs.

| Question | LazyGraphRAG-style | HippoRAG 2 |
|---|---|---|
| Which AWS services did *Is GraphRAG Needed?* use? | Correct | Correct, slightly more detail |
| Which embedding model did UnWeaver use? | Did not find it, and said so | Correct (Qwen3-Embedding-4B) |
| How does GraphRAG compare with vector RAG in two of the papers? | Covered both, but missed some scores | Accurate for UnWeaver, retrieved nothing from GraphRAG-Bench |
| Why does graph RAG underperform? | Drew on all three papers | Drew on one paper |
| Time per question | 13–22 s | 6–10 s |

- The LazyGraphRAG-style system covered more papers on broad questions. HippoRAG 2
  was faster. Neither fully answered the two-paper comparison.
- Neither was reliably better on specific facts. In a later check, asking which
  embedding model *Is GraphRAG Needed?* used, the result flipped: the
  LazyGraphRAG-style system found it (Amazon Titan Text Embedding v2) and
  HippoRAG 2 did not.
- Indexing with HippoRAG 2 used an LLM, at an estimated cost of $0.08 for these
  papers. The LazyGraphRAG-style index used none. Questions to either use an LLM.
- The LazyGraphRAG-style results say nothing about Microsoft's own version.

Two problems changed the results enough to be worth knowing about:

- **Label every chunk with its source.** Without paper names on the chunks, the
  LazyGraphRAG-style system credited one paper's embedding model to another.
- **Tell the model to extract, not reply.** HippoRAG 2 sends each passage as a
  bare chat message. Claude summarised 28 of them instead of extracting
  entities, and indexing failed until `hipporag2/rag.py` reworded the prompts.

| Index | Chunks | Graph |
|---|---|---|
| HippoRAG 2 | 78 of about 3,000 characters | 955 phrases, 1,574 facts |
| LazyGraphRAG-style | 278 of 200 tokens | about 216 communities over 4 levels |

## Set up

Built and tested on an Intel Mac only. See [Other machines](#other-machines).

1. Install [uv](https://docs.astral.sh/uv/) and [Ollama](https://ollama.com),
   start Ollama, then download the embedding model (1.2 GB):

       ollama pull bge-m3

2. Clone the repo:

       git clone https://github.com/paulbryan/graphrag-comparison.git
       cd graphrag-comparison

3. Choose the LLM. Copy the settings file, then edit `.env`:

       cp .env.example .env

   - `LLM_PROVIDER=anthropic` uses Claude Haiku 5.5. Set `ANTHROPIC_API_KEY`.
     Text from the papers is sent to Anthropic.
   - `LLM_PROVIDER=local` uses `gemma4:e2b`; run `ollama pull gemma4:e2b`
     first. It is slow on a CPU: one small question to an early version of the
     LazyGraphRAG-style system took about 3 minutes and missed the answer.
     HippoRAG 2 has not been tested this way.

4. Download the papers, which are not included in this repo:

       mkdir -p data/pdfs
       for id in 2506.05690v3 2603.29875v3 2606.25656v1; do
         curl -fL -o data/pdfs/$id.pdf https://arxiv.org/pdf/$id
       done

5. Extract the text and build both indexes. uv installs Python 3.11 and the
   packages the first time:

       (cd hipporag2 && uv run python ../shared/prepare_text.py && uv run rag.py index)
       (cd lazygraphrag && uv run rag.py index)

   On a 2018 Intel Mac mini the LazyGraphRAG-style index took about 6 minutes.

## Ask a question

Ollama must be running, unless both your LLM and embeddings are in the cloud.

    (cd hipporag2 && uv run rag.py ask "your question")
    (cd lazygraphrag && uv run rag.py ask "your question" --budget 40)

`--budget` is the most chunks the LLM will check for relevance.

## Use a cloud embedding model

By default `bge-m3` runs in Ollama. Both systems can use any OpenAI-compatible
embeddings endpoint instead, set in `.env`. Your text and questions are then sent
to that provider, which charges for them.

The settings and the proxy were tested with a stand-in 3072-dimension model. The
Azure, AWS and Google examples below follow the providers' documentation and have
**not been run against a live account**.

### Azure OpenAI

Deploy an embedding model in your Azure OpenAI resource, then add to `.env`:

    EMBEDDING_BASE_URL=https://YOUR-RESOURCE.openai.azure.com/openai/v1/
    EMBEDDING_MODEL=your-deployment-name
    EMBEDDING_API_KEY=your-azure-key
    EMBEDDING_DIM=3072

`EMBEDDING_MODEL` is the deployment name, not the model name. Use 3072 for
`text-embedding-3-large` and 1536 for `text-embedding-3-small`.

### AWS Bedrock and Google Vertex AI

These go through [LiteLLM](https://docs.litellm.ai), a small local proxy that
gives them an OpenAI-compatible endpoint.

1. Sign in to the cloud account:
   - AWS: run `aws configure` (or `aws sso login`). Your account needs access to
     Titan Text Embeddings V2 in Bedrock.
   - Google: run `gcloud auth application-default login`, and enable the Vertex
     AI API in your project.

2. In `litellm.yaml`, set your AWS region, or your Google project and location.

3. Make a key for the proxy with `echo "sk-$(openssl rand -hex 24)"`, then add
   one of these to `.env`:

       # AWS
       EMBEDDING_BASE_URL=http://localhost:4000/v1
       EMBEDDING_MODEL=titan-embed-v2
       EMBEDDING_API_KEY=the-key-you-made
       EMBEDDING_DIM=1024

       # Google
       EMBEDDING_BASE_URL=http://localhost:4000/v1
       EMBEDDING_MODEL=gemini-embedding
       EMBEDDING_API_KEY=the-key-you-made
       EMBEDDING_DIM=3072
       EMBEDDING_BATCH=1

4. Start the proxy and leave it running, both to index and to ask:

       LITELLM_MASTER_KEY=the-key-you-made uvx --python 3.11 \
         --with 'a2a-sdk>=1.1,<2' --with google-auth --with boto3 \
         --from 'litellm[proxy]==1.114.0' \
         litellm --config litellm.yaml --host 127.0.0.1 --port 4000

### Rebuild the indexes

Vectors from different models cannot be mixed, so after any change of embedding
model run both index commands again:

    (cd hipporag2 && uv run rag.py index)
    (cd lazygraphrag && uv run rag.py index)

HippoRAG 2 reuses the facts it has already extracted, so this does not repeat
the LLM cost.

## Use your own PDFs

Put them in `data/pdfs` and repeat step 5. To give a paper a readable name in
answers, add it to `PAPERS` in `shared/prepare_text.py`.

- HippoRAG 2 only processes new text, and does not remove text you have deleted
  or changed. Delete `hipporag2/index` to start again.
- HippoRAG 2 keeps a separate index per LLM, so index again after changing it.
- Reference lists are left out unless you pass `--keep-references` to
  `prepare_text.py`.

## Other machines

Each `pyproject.toml` pins older packages because newer ones have no Intel Mac
build, and limits uv to that platform. Elsewhere, remove the `environments` and
`override-dependencies` lines, then run `uv lock` in each folder. This has not
been tested.

## Papers

- [When to use Graphs in RAG (GraphRAG-Bench)](https://arxiv.org/abs/2506.05690v3)
- [UnWeaving the knots of GraphRAG (UnWeaver)](https://arxiv.org/abs/2603.29875v3)
- [Is GraphRAG Needed? From Basic RAG to Graph-/Agentic Solutions](https://arxiv.org/abs/2606.25656v1)
