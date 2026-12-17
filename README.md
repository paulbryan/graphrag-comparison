# GraphRAG comparison

Four ways to answer questions over the same three papers about GraphRAG: basic
RAG, two systems that build a graph, and an agent that searches without one. Embeddings run
locally in Ollama or come from a cloud provider.

| Folder | What it is |
|---|---|
| `basicrag/` | Basic RAG, the baseline. One vector search, then one answer from the top 5 passages. |
| `hipporag2/` | [HippoRAG 2](https://github.com/OSU-NLP-Group/HippoRAG), pinned to a commit. An LLM extracts facts while indexing. |
| `lazygraphrag/` | LazyGraphRAG-style. Microsoft's `graphrag` package builds a noun-phrase graph without an LLM. The query step is **our own version** of the approach Microsoft described, because LazyGraphRAG itself has not been released. |
| `agenticrag/` | Agentic RAG. No graph: an LLM gets a vector search tool and a "read around this passage" tool, and keeps looking until it can answer. |
| `shared/` | PDF text extraction, passages and model settings. |
| `eval/` | The questions, the scoring, every saved answer, and the code that draws the pictures. |

```mermaid
flowchart LR
  P[PDF text] --> B1 & L1 & H1 & A1
  subgraph Basic[Basic RAG]
    B1[Embed passages<br/>no LLM] --> B2[Top 5 passages]
  end
  subgraph Lazy[LazyGraphRAG-style]
    L1[Link noun phrases<br/>no LLM] --> L2[Group into<br/>communities] --> L3[LLM checks up to<br/>40 chunks] --> L4[LLM lists<br/>the facts]
  end
  subgraph Hippo[HippoRAG 2]
    H1[LLM extracts<br/>facts] --> H2[Match question<br/>to facts] --> H3[Spread through<br/>the graph] --> H4[Top 5 passages]
  end
  subgraph Agent[Agentic RAG]
    A1[Embed passages<br/>no LLM] --> A2[LLM picks<br/>a search] --> A3[LLM reads<br/>the results]
    A3 -->|not enough yet| A2
  end
  B2 & L4 & H4 & A3 --> Z[LLM writes the answer]
```

## Results

Five questions, three runs each, with Claude Haiku 5.5 and `bge-m3`. This is a
smoke test, not a benchmark: five questions on three papers cannot rank these
methods in general.

![Share of expected facts found by each system for each question](docs/images/facts-found.png)

| Question | Basic RAG | LazyGraphRAG-style | HippoRAG 2 | Agentic RAG |
|---|---|---|---|---|
| Which AWS services did *Is GraphRAG Needed?* use? (4 facts) | 4, 4, 4 | 4, 4, 4 | 4, 4, 4 | 4, 4, 4 |
| Which embedding model did UnWeaver use? (1) | 0, 0, 0 | 0, 0, 0 | 1, 1, 1 | 0, 0, 0 |
| Which embedding model did *Is GraphRAG Needed?* use? (1) | 0, 0, 0 | 1, 1, 1 | 0, 0, 0 | 0, 0, 0 |
| How did Microsoft's GraphRAG do against vector RAG in UnWeaver and in GraphRAG-Bench? (8 scores) | 2, 4, 4 | 2, 3, 2 | 2, 4, 2 | 4, 3, 4 |
| Why does graph RAG underperform? (3 papers cited) | 2, 2, 2 | 2, 2, 2 | 1, 1, 1 | 3, 3, 3 |

Each number is the facts found in one run.

![Average seconds and LLM tokens per question for each system](docs/images/cost-per-question.png)

**What this shows**

- **Basic RAG held up well.** It was the fastest and used the fewest tokens, and
  the graph systems did not clearly beat it. It matched or beat HippoRAG 2 on
  every question but one, and matched or beat the LazyGraphRAG-style system on
  every question but one.
- **Agentic RAG was the only one to use all three papers on the broad question**,
  because it can search each paper separately. It uses the same index as basic
  RAG, so the gain comes from the extra searching. On the other questions the two
  were level or nearly so.
- **No system was reliable on small facts.** Each missed at least one embedding
  model that is stated in the text. They said they could not find it rather than
  making one up.
- **No system fully answered the two-paper question.** Basic RAG, HippoRAG 2 and
  the agent got no GraphRAG-Bench scores. The LazyGraphRAG-style system found up
  to two.
- **The LazyGraphRAG-style system was the slowest and used the most tokens**,
  because it checks up to 40 chunks one at a time. One of
  its answers also got a comparison wrong, saying 39.10 is below 38.26.

**Basic RAG's misses were near misses.** The passages naming the two embedding
models ranked 12th and 7th, just outside the top 5. With `--top 20` basic RAG
found the first in all three runs and the second in two of three, and its other
scores were as good or better. That took about 23,000 tokens per question instead
of 6,000. This was a follow-up check, so it is not in the charts or
`eval/results.json`.

**How it was scored.** `eval/questions.json` lists the names and numbers expected
in each answer, and `eval/run.py` checks whether they appear. It does not catch
wrong statements elsewhere in an answer. For the last question it only checks
which papers are cited, not how good the reasons are. The other four questions
were also used while building the two graph systems; the third was added after a
surprising result. Every answer is in [`eval/results.json`](eval/results.json).

**Not quite like for like.** Basic RAG, HippoRAG 2 and agentic RAG share the same
3,000-character passages; the LazyGraphRAG-style system uses 200-token chunks. Its results say
nothing about Microsoft's own version.

## The graphs

Each dot is a name or phrase, coloured by the paper it came from.

![LazyGraphRAG-style graph, with the three papers in separate clusters joined by shared terms](docs/images/lazygraphrag-graph.png)

![HippoRAG 2 graph, with GraphRAG and RAG as hubs joining the papers](docs/images/hipporag2-graph.png)

| Index | Pieces of text | Graph | LLM cost to build |
|---|---|---|---|
| LazyGraphRAG-style | 278 of 200 tokens | 850 phrases, 8,317 links, 216 communities | None |
| HippoRAG 2 | 78 of about 3,000 characters | 955 phrases, 1,574 facts | About $0.08 (estimate) |
| Basic RAG and agentic RAG | The same 78 | None | None |

## Lessons

- **Label every chunk with its source.** Without paper names on the chunks, the
  LazyGraphRAG-style system credited one paper's embedding model to another.
- **Tell the model to extract, not reply.** HippoRAG 2 sends each passage as a
  bare chat message. Claude summarised 28 of them instead of extracting
  entities, and indexing failed until `hipporag2/rag.py` reworded the prompts.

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
     The others have not been tested this way.

4. Download the papers, which are not included in this repo:

       mkdir -p data/pdfs
       for id in 2506.05690v3 2603.29875v3 2606.25656v1; do
         curl -fL -o data/pdfs/$id.pdf https://arxiv.org/pdf/$id
       done

5. Extract the text and build the indexes. Basic RAG and
   agentic RAG share one. uv installs Python 3.11 and the
   packages the first time:

       (cd hipporag2 && uv run python ../shared/prepare_text.py && uv run rag.py index)
       (cd lazygraphrag && uv run rag.py index)
       (cd basicrag && uv run rag.py index)

   On a 2018 Intel Mac mini the LazyGraphRAG-style index took about 6 minutes.

## Ask a question

Ollama must be running, unless both your LLM and embeddings are in the cloud.

    (cd basicrag && uv run rag.py ask "your question" --top 5)
    (cd hipporag2 && uv run rag.py ask "your question")
    (cd lazygraphrag && uv run rag.py ask "your question" --budget 40)
    (cd agenticrag && uv run rag.py ask "your question" --steps 6)

`--top` is how many passages the LLM reads. `--budget` is the most chunks the LLM will check for relevance. `--steps` is the
most rounds of searching the agent gets.

## Run the evaluation

    python3 eval/run.py          # about 10 minutes; replaces eval/results.json
    uv run eval/charts.py        # redraws docs/images

Change or add questions in `eval/questions.json`. `python3 eval/run.py --systems basicrag`
runs only the systems you name and keeps the other answers. `python3 eval/run.py --rescore`
scores the saved answers again without asking anything.

## Use a cloud embedding model

By default `bge-m3` runs in Ollama. All the systems can use any OpenAI-compatible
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
model run the index commands again:

    (cd hipporag2 && uv run rag.py index)
    (cd lazygraphrag && uv run rag.py index)
    (cd basicrag && uv run rag.py index)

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

The two graph systems' `pyproject.toml` files pin older packages because newer ones have no Intel Mac
build, and limit uv to that platform. Elsewhere, remove the `environments` and
`override-dependencies` lines, then run `uv lock` in each of those folders. This has not
been tested.

## Papers

- [When to use Graphs in RAG (GraphRAG-Bench)](https://arxiv.org/abs/2506.05690v3)
- [UnWeaving the knots of GraphRAG (UnWeaver)](https://arxiv.org/abs/2603.29875v3)
- [Is GraphRAG Needed? From Basic RAG to Graph-/Agentic Solutions](https://arxiv.org/abs/2606.25656v1)
