# GraphRAG comparison

Ten ways to answer questions over the same three papers about GraphRAG: basic
RAG, hybrid search with reranking, three systems that build a graph, corrective RAG
built with LangGraph, query decomposition, two agents that search without a graph
(one modelled on [Eris](https://github.com/gkoos/eris)), and no retrieval at all. Four of them were also run on a contextual retrieval index. Embeddings run locally in Ollama or
come from a cloud provider.

| Folder | What it is |
|---|---|
| `basicrag/` | Basic RAG, the baseline. One vector search, then one answer from the top 5 passages. |
| `hybridrag/` | Hybrid RAG. Merges keyword search (BM25) with vector search, then an LLM picks the best 5 of 30 passages to answer from. |
| `hipporag2/` | [HippoRAG 2](https://github.com/OSU-NLP-Group/HippoRAG), pinned to a commit. An LLM extracts facts while indexing. |
| `light-rag/` | [LightRAG](https://github.com/HKUDS/LightRAG) (`lightrag-hku` 1.5.8). An LLM extracts entities and relations while indexing; questions are matched to both, plus the closest passages ("mix" mode). |
| `lazygraphrag/` | LazyGraphRAG-style. Microsoft's `graphrag` package builds a noun-phrase graph without an LLM. The query step is **our own version** of the approach Microsoft described, because LazyGraphRAG itself has not been released. |
| `correctiverag/` | Corrective RAG, built with [LangGraph](https://github.com/langchain-ai/langgraph). An LLM grades the passages from each search, keeps the useful ones, and rewrites the search up to twice if something is missing. No graph of the papers: LangGraph's "graph" is the workflow. |
| `decomprag/` | Query decomposition. An LLM splits the question into up to 4 sub-questions, each gets its own vector search, and one answer is written from everything found. |
| `agenticrag/` | Agentic RAG. No graph: an LLM gets a vector search tool and a "read around this passage" tool, and keeps looking until it can answer. |
| `erisrag/` | Eris-style agent: our version of the design behind [Eris](https://github.com/gkoos/eris) and [eris-mcp](https://github.com/gkoos/eris-mcp), combined with what scored best here. The agent gets hybrid search (BM25 and vectors, reciprocal rank fusion, at most 3 passages per paper) over the contextual index, a "read the section" tool and a "read the whole paper" tool (once per question). |
| `noretrieval/` | No RAG. Gives the LLM all three papers, about 75,000 tokens, with every question. |
| `shared/` | PDF text extraction, passages, model settings, and the vector index. `VECTOR_INDEX=contextual` switches the systems that use it to [contextual retrieval](https://www.anthropic.com/news/contextual-retrieval): an LLM writes a note placing each passage in its paper, and the note is embedded (and keyword-searched) with the passage. |
| `eval/` | The questions, the scoring, every saved answer, and the code that draws the pictures. |

```mermaid
flowchart LR
  P[PDF text] --> B1 & Y1 & L1 & H1 & G1 & C1 & D1 & A1 & E1 & N1
  subgraph Basic[Basic RAG]
    B1[Embed passages<br/>no LLM] --> B2[Top 5 passages]
  end
  subgraph Hybrid[Hybrid + rerank]
    Y1[Embed passages<br/>no LLM] --> Y2[Vector and<br/>keyword search] --> Y3[LLM picks the<br/>best 5 of 30]
  end
  subgraph Lazy[LazyGraphRAG-style]
    L1[Link noun phrases<br/>no LLM] --> L2[Group into<br/>communities] --> L3[LLM checks up to<br/>40 chunks] --> L4[LLM lists<br/>the facts]
  end
  subgraph Hippo[HippoRAG 2]
    H1[LLM extracts<br/>facts] --> H2[Match question<br/>to facts] --> H3[Spread through<br/>the graph] --> H4[Top 5 passages]
  end
  subgraph Light[LightRAG]
    G1[LLM extracts entities<br/>and relations] --> G2[LLM picks<br/>keywords] --> G3[Match entities,<br/>relations, passages]
  end
  subgraph Corrective[Corrective RAG]
    C1[Embed passages<br/>no LLM] --> C2[Vector search] --> C3[LLM grades<br/>the passages]
    C3 -->|something missing| C4[LLM rewrites<br/>the search] --> C2
  end
  subgraph Decomp[Query decomposition]
    D1[Embed passages<br/>no LLM] --> D2[LLM splits<br/>the question] --> D3[One search<br/>per part]
  end
  subgraph Agent[Agentic RAG]
    A1[Embed passages<br/>no LLM] --> A2[LLM picks<br/>a search] --> A3[LLM reads<br/>the results]
    A3 -->|not enough yet| A2
  end
  subgraph Eris[Eris-style agent]
    E1[Contextual index<br/>LLM notes] --> E2[LLM picks a hybrid search,<br/>section or whole paper] --> E3[LLM reads<br/>the results]
    E3 -->|not enough yet| E2
  end
  subgraph None[No retrieval]
    N1[All three papers]
  end
  B2 & Y3 & L4 & H4 & G3 & C3 & D3 & A3 & E3 & N1 --> Z[LLM writes the answer]
```

## Results

Thirty questions, three runs each, with Claude Haiku 5.5 and `bge-m3`. The scores
in the chart use the 25 questions written before the hybrid, no-retrieval and later systems
were built. The five
original questions are shown separately, because the systems were adjusted while using them.
This is still a small test: it says little about larger or different collections.

![Share of expected facts found by each system for each kind of question](docs/images/facts-found.png)

| System | Facts found, 25 new questions | Each run | Seconds | Tokens |
|---|---|---|---|---|
| No retrieval | 99% | 96, 100, 100 | 3.2 | 75,234 |
| Eris-style agent | 97% | 96, 98, 96 | 4.3 | 10,873 |
| Agentic RAG | 95% | 95, 95, 96 | 4.4 | 12,342 |
| LightRAG | 91% | 92, 91, 90 | 5.3 | 47,404 |
| LazyGraphRAG-style | 90% | 91, 89, 89 | 17.1 | 22,451 |
| Corrective RAG | 89% | 89, 91, 88 | 6.1 | 18,355 |
| Hybrid + rerank | 87% | 87, 84, 89 | 3.5 | 38,603 |
| Query decomposition | 83% | 81, 83, 87 | 3.4 | 7,760 |
| HippoRAG 2 | 78% | 85, 75, 75 | 8.3 | 10,711 |
| Basic RAG | 76% | 76, 76, 76 | 2.5 | 6,015 |

Seconds and tokens are averages per question, over all 30. Corrective RAG,
LightRAG, query decomposition and the Eris-style agent were run later than the others, so compare their seconds loosely.

![Average seconds and LLM tokens per question for each system](docs/images/cost-per-question.png)

![Basic, hybrid, corrective and agentic RAG on the plain and contextual indexes](docs/images/contextual-index.png)

| System | Plain index | Contextual index | Across papers, plain | Across papers, contextual |
|---|---|---|---|---|
| Basic RAG | 76% | 88% | 40% | 60% |
| Hybrid + rerank | 87% | 88% | 42% | 60% |
| Corrective RAG | 89% | 89% | 74% | 77% |
| Agentic RAG | 95% | 96% | 88% | 88% |

**What this shows**

- **With only three papers, you do not need RAG.** Giving the LLM everything scored
  highest and was nearly the fastest. It used the most tokens, and it stops working
  once the text outgrows the model's context window. It was not perfect: one run said
  the papers had no indexing times, which are in a table.
- **The Eris-style agent was the best of the systems that search**, at 97%, with 92% on
  questions across papers and fewer tokens than the plain agent. It is only a point
  ahead of the plain agent on the contextual index (96%), so most of its lead comes from
  the agent loop and the contextual index rather than from hybrid search or section reads.
- **Reranking did not clearly help the Eris-style agent.** An LLM reranker made it worse
  (93%, against 97%) at 5.4 times the tokens. Two local reranking models scored 95% and
  98%, within the agent's own run-to-run spread, and on this CPU added 21 to 141 seconds a
  question. See [Reranking](#reranking).
- **Agentic RAG came next**, on either index. It used about a sixth of the
  tokens of no retrieval, and the same index as basic RAG.
- **Questions across several papers separated the systems most.** The agent found 88%
  of those facts (the Eris-style agent 92%), LightRAG and corrective RAG 74% and query decomposition 67%. The
other four that search found 32% to 46%, because one search
  tends to fill up with passages from one or two papers.
- **Corrective RAG beat basic RAG but not the agent.** Checking each search and trying
  again helped most on questions across papers (74%, against 40% for basic RAG). It
  answered from the first search in half the runs. The agent still found more with
  about a third fewer tokens, probably because it can aim each search at one paper, run
  several at once, and read around a passage.
- **Contextual retrieval was the cheapest big gain.** Adding the notes lifted basic RAG
  from 76% to 88%, and cross-paper questions from 40% to 60%, with no extra cost per
  question. Writing the notes took 2.3 million LLM tokens once, because each of the 78
  passages was sent with its whole paper. It helped the systems that already search
  harder much less: hybrid +1, corrective 0, agentic +1 point.
- **LightRAG was the best graph system**, at 91%, and level with corrective RAG on
  cross-paper questions. It sends a lot to the LLM, about 47,000 tokens a question,
  because by default it fills the prompt with entities, relations and passages.
- **Splitting the question helped less than expected.** Query decomposition reached 83%,
  above basic RAG but below hybrid and corrective RAG. It improved cross-paper questions
  (67%), but splitting single-paper questions sometimes searched too narrowly: it missed
  every expected fact in a question about the authors' advice in all three runs. The agent
  does better because it reads results before deciding what to search next.
- **Hybrid search with reranking beat basic RAG, at a price.** It fixed several small
  misses, but not the cross-paper questions (42%). Having the LLM read 30 passages to
  choose 5 took about six times basic RAG's tokens, three times the agent's.
- **Building a graph did not clearly pay off.** The LazyGraphRAG-style system beat basic
  RAG but was the slowest. HippoRAG 2 scored about the same as basic RAG.
- **Small gaps mean little.** The middle scores are close, and HippoRAG 2 moved by 10
  points between runs.
- **No system invented an answer** to the two questions the papers do not answer.

**The five original questions** (facts found in each run)

| Question | Basic | Hybrid | Lazy-style | HippoRAG 2 | LightRAG | Corrective | Decomposition | Agentic | Eris-style | No retrieval |
|---|---|---|---|---|---|---|---|---|---|---|
| Which AWS services did *Is GraphRAG Needed?* use? (4 facts) | 4, 4, 4 | 4, 4, 4 | 4, 4, 4 | 4, 4, 4 | 4, 4, 4 | 4, 4, 4 | 4, 4, 4 | 4, 4, 4 | 4, 4, 4 | 4, 4, 4 |
| Which embedding model did UnWeaver use? (1) | 0, 0, 0 | 1, 1, 1 | 0, 0, 0 | 1, 1, 1 | 1, 1, 1 | 1, 0, 1 | 0, 0, 0 | 0, 0, 0 | 0, 0, 0 | 1, 1, 1 |
| Which embedding model did *Is GraphRAG Needed?* use? (1) | 0, 0, 0 | 1, 0, 1 | 1, 1, 1 | 0, 0, 0 | 1, 1, 1 | 1, 1, 0 | 0, 0, 0 | 0, 0, 0 | 1, 1, 1 | 1, 1, 1 |
| How did Microsoft's GraphRAG do against vector RAG in two papers? (8 scores) | 4, 2, 4 | 0, 0, 0 | 4, 4, 2 | 2, 2, 2 | 2, 2, 2 | 4, 4, 2 | 4, 2, 4 | 7, 4, 4 | 6, 4, 7 | 5, 7, 8 |
| Why does graph RAG underperform? (3 papers cited) | 2, 2, 2 | 2, 1, 2 | 2, 2, 2 | 1, 1, 1 | 2, 3, 2 | 2, 2, 3 | 3, 3, 3 | 3, 3, 3 | 3, 3, 3 | 3, 3, 2 |

Hybrid search scored 0 on the two-paper question because the LLM chose passages that
describe the results in words over the tables that hold the numbers.

### Reranking

`shared/rerank.py` holds rerank providers that the Eris-style agent can use for every search
(`RERANK_PROVIDER`): `llm` has the chat model pick the best passages, `cohere` calls any
endpoint in Cohere's `/rerank` format (Cohere, Jina, Voyage, vLLM, llama.cpp's server), and
`tei` calls Hugging Face's Text Embeddings Inference. Eris itself has no reranker.

All three were run on this Intel Mac. `tei` used Text Embeddings Inference in Docker
(`cpu-latest` image) serving `BAAI/bge-reranker-base`, which reads only the first 512 tokens
of a passage. `cohere` used llama.cpp's server (`--pooling rank`) serving `bge-reranker-v2-m3`
(the `gpustack/bge-reranker-v2-m3-GGUF` Q8_0 conversion), which reads whole passages. That model
took about 100 seconds to rerank 30 passages on this CPU, so it was run once over the 30
questions, not three times.

| Eris-style agent | Facts found, 25 new questions | Each run | Across papers | Seconds | Tokens |
|---|---|---|---|---|---|
| Without reranking | 97% | 96, 98, 96 | 92% | 4.3 | 10,873 |
| `llm`: Claude Haiku 5.5 picks the best 6 of 30 | 93% | 93, 92, 94 | 81% | 6.2 | 58,583 |
| `tei`: bge-reranker-base | 95% | 96, 95, 95 | 94% | 25.7 | 13,438 |
| `cohere`: bge-reranker-v2-m3, one run | 98% | 98 | 88% | 145.4 | 11,396 |

Seconds and tokens are averages per question over all 30 questions, like the main table. Seconds
include the reranker running on this CPU; a GPU or a hosted service would be far quicker.
Tokens are LLM tokens only, so the two local rerankers add little to them.

The LLM reranker found UnWeaver's embedding model in all three runs, which no run without
reranking did, but lost the size of GraphRAG-Bench in every run, and more on questions
comparing papers. The two reranking models did better than the LLM: both got both settings in
a question about graph search limits, which the agent alone never did. Their overall scores
are within the agent's own spread (96 to 98% a run), and the 98% is from a single run, so this
does not show that they help. Reranking helps a single search that has to get its few passages
right, as in hybrid RAG; an agent that searches again already does much of that job.

**Why an LLM does the reranking.** On the original questions, free local rerankers were
either too slow on this CPU (30 to 78 seconds per question) or ranked the needed passages
lower. An LLM took about a second.

**How it was scored.** `eval/questions.json` lists the names and numbers expected
in each answer, and `eval/run.py` checks whether they appear. Each question counts equally.
It does not catch wrong statements elsewhere in an answer. For the "underperform" question it
only checks which papers are cited. The 25 new questions were fixed before the hybrid, no-retrieval and later
systems were built. Some scoring patterns were corrected after a trial run, then every system
was run again. The later systems and the contextual index came after that, with the questions and scoring unchanged. Every answer is in [`eval/results.json`](eval/results.json).

**Not quite like for like.** Basic, hybrid, corrective, decomposition and agentic RAG, the Eris-style agent, HippoRAG 2 and LightRAG share the same
3,000-character passages (LightRAG split 4 long ones again, into 82 chunks); the LazyGraphRAG-style system uses 200-token chunks.
LightRAG gets its context from its own package but writes the answer with the same prompt as the others.
Its context numbers each passage and lists the sources at the end; that list is replaced with the paper
name on each passage, as the other systems give it, so answers cite papers by name. Its results say
nothing about Microsoft's own version. Corrective RAG here also differs from the
[published method](https://arxiv.org/abs/2401.15884), which searches the web when its own
documents fall short. Ours searches the same papers again, so that it has no extra
sources, and retries when its grader says something is missing. The Eris-style agent is
not Eris: it reuses our passages and index rather than Eris's chunking and PDF extraction,
and as the extracted text has no headings, its "section" is a passage and the two on each side.

## The graphs

Each dot is a name or phrase, coloured by the paper it came from.

![LazyGraphRAG-style graph, with the three papers in separate clusters joined by shared terms](docs/images/lazygraphrag-graph.png)

![HippoRAG 2 graph, with GraphRAG and RAG as hubs joining the papers](docs/images/hipporag2-graph.png)

| Index | Pieces of text | Graph | LLM cost to build |
|---|---|---|---|
| LazyGraphRAG-style | 278 of 200 tokens | 850 phrases, 8,317 links, 216 communities | None |
| HippoRAG 2 | 78 of about 3,000 characters | 955 phrases, 1,574 facts | About $0.08 (estimate) |
| LightRAG | The same 78, as 82 chunks | 806 entities, 1,149 relations | About 220 LLM calls |
| Contextual index | The same 78 | None | 2.3 million tokens, once |
| Basic, hybrid, corrective, decomposition and agentic RAG, Eris-style agent | The same 78 | None | None |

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
     The others have not been tested this way. `hybridrag` and `noretrieval` send
     long prompts, and Ollama cuts off anything past its context length, so raise
     that first (for example `OLLAMA_CONTEXT_LENGTH=131072 ollama serve`).

4. Download the papers, which are not included in this repo:

       mkdir -p data/pdfs
       for id in 2506.05690v3 2603.29875v3 2606.25656v1; do
         curl -fL -o data/pdfs/$id.pdf https://arxiv.org/pdf/$id
       done

5. Extract the text and build the indexes. Basic, hybrid, corrective,
   decomposition and agentic RAG share one, the Eris-style agent uses the contextual one, and `noretrieval` needs none. uv installs Python 3.11 and the
   packages the first time:

       (cd hipporag2 && uv run python ../shared/prepare_text.py && uv run rag.py index)
       (cd lazygraphrag && uv run rag.py index)
       (cd basicrag && uv run rag.py index)
       (cd light-rag && uv run rag.py index)                       # about 30 minutes
       (cd erisrag && uv run rag.py index)   # contextual index, needed by erisrag and the -ctx runs; sends each paper once per passage

   On a 2018 Intel Mac mini the LazyGraphRAG-style index took about 6 minutes.

## Ask a question

Ollama must be running, unless both your LLM and embeddings are in the cloud.

    (cd basicrag && uv run rag.py ask "your question" --top 5)
    (cd hybridrag && uv run rag.py ask "your question" --top 5 --pool 30)
    (cd hipporag2 && uv run rag.py ask "your question")
    (cd lazygraphrag && uv run rag.py ask "your question" --budget 40)
    (cd light-rag && uv run rag.py ask "your question")
    (cd correctiverag && uv run rag.py ask "your question" --retries 2)
    (cd decomprag && uv run rag.py ask "your question" --parts 4 --per-part 4)
    (cd agenticrag && uv run rag.py ask "your question" --steps 6)
    (cd erisrag && uv run rag.py ask "your question" --steps 6)     # needs the contextual index
    (cd erisrag && RERANK_PROVIDER=llm uv run rag.py ask "your question")
    (cd noretrieval && uv run rag.py ask "your question")

`--top` is how many passages the answer is written from. `--pool` is how many the LLM
chooses them from. `--budget` is the most chunks the LLM will check for relevance. `--steps` is the
most rounds of searching the agent gets. `--retries` is the most times corrective RAG
rewrites its search. `--parts` and `--per-part` are the most sub-questions and the passages
found for each. Put `VECTOR_INDEX=contextual` before `uv run` to use the contextual index with
basic, hybrid, corrective, decomposition or agentic RAG. To rerank the Eris-style agent's searches with
a hosted or self-hosted reranker, set for example `RERANK_PROVIDER=cohere`,
`RERANK_BASE_URL=https://api.cohere.com/v2`, `RERANK_MODEL=rerank-v3.5` and `RERANK_API_KEY`; for Text
Embeddings Inference, `RERANK_PROVIDER=tei` and its address, such as `http://localhost:8080`.

## Run the evaluation

    python3 eval/run.py          # several hours; replaces eval/results.json
    uv run eval/charts.py        # redraws docs/images

Change or add questions in `eval/questions.json`. `python3 eval/run.py --systems basicrag basicrag-ctx`
runs only the systems you name and keeps the other answers. `python3 eval/run.py --rescore`
scores the saved answers again without asking anything. A name ending in `-ctx` runs that system on the contextual index, and `erisrag-rerank`, `erisrag-tei` and `erisrag-cohere` run the Eris-style agent with the `llm`,
`tei` and `cohere` rerankers. Point the last two at their services with `RERANK_TEI_URL` and
`RERANK_COHERE_URL` (or one `RERANK_BASE_URL`), and give `cohere` a `RERANK_MODEL`.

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
    (cd basicrag && VECTOR_INDEX=contextual uv run rag.py index)
    rm -rf light-rag/index && (cd light-rag && uv run rag.py index)

HippoRAG 2 reuses the facts it has already extracted, so this does not repeat
the LLM cost. Rebuilding LightRAG and the contextual index does repeat it.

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
