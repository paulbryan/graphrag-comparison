# /// script
# requires-python = ">=3.11,<3.12"
# dependencies = ["igraph", "matplotlib", "numpy<2", "pandas<2.3", "pyarrow<20"]
# ///
"""Draw the README pictures from eval/results.json and the two graph indexes.

    uv run eval/charts.py
"""
import json
import pickle
from collections import defaultdict
from pathlib import Path

import igraph as ig
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D
from matplotlib.patheffects import withStroke

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "docs/images"
SYSTEMS = {"basicrag": ("Basic RAG", "#f2a600"), "hybridrag": ("Hybrid + rerank", "#d6409f"),
           "lazygraphrag": ("LazyGraphRAG-style", "#257de0"), "hipporag2": ("HippoRAG 2", "#f47230"),
           "light-rag": ("LightRAG", "#0aa5c2"), "correctiverag": ("Corrective RAG", "#a3472a"),
           "decomprag": ("Query decomposition", "#9c27b0"), "agenticrag": ("Agentic RAG", "#00b894"),
           "erisrag": ("Eris-style agent", "#5d7a00"), "noretrieval": ("No retrieval", "#6a4ce2")}
# Systems run on both indexes, and the colours for each index.
CONTEXTUAL = ["basicrag", "hybridrag", "correctiverag", "agenticrag"]
INDEXES = {"": ("Plain index", "#9e9e9e"), "-ctx": ("Contextual index", "#257de0")}
KINDS = {"all": "All new questions", "fact": "Small facts", "table": "Numbers in tables", "explain": "Explanations",
         "cross": "Across papers", "absent": "Answer not in the papers"}
PAPERS = {"GraphRAG-Bench paper": "#f2a600", "UnWeaver paper": "#6a4ce2", "Is GraphRAG Needed paper": "#008a17"}
INK, SOFT, GRID, AXIS, SHARED = "#191919", "#666666", "#e7e7e7", "#c2c2c2", "#191919"
plt.rcParams.update({"font.family": ["Helvetica Neue", "Arial", "DejaVu Sans"], "font.size": 11, "text.color": INK,
                     "axes.edgecolor": AXIS, "xtick.color": SOFT, "ytick.color": INK, "savefig.dpi": 200})


def heading(fig, title: str, subtitle: str) -> None:
    """Title and subtitle at fixed distances (in inches) from the top."""
    height = fig.get_figheight()
    fig.text(0.02, 1 - 0.2 / height, title, size=16, weight="bold", va="top")
    fig.text(0.02, 1 - 0.55 / height, subtitle, size=11, color=SOFT, va="top")


def bare(ax, keep: str) -> None:
    for side, spine in ax.spines.items():
        spine.set_visible(side == keep)
    ax.tick_params(length=0)


def facts_chart(results: pd.DataFrame, questions: list[dict]) -> None:
    """One panel per kind of question, new questions only. Every question counts equally."""
    new = {q["id"]: q for q in questions if q["set"] == "new"}
    results = results[results.question.isin(new)]
    results = results.assign(share=[100 * len(f) / len(new[q]["facts"]) for f, q in zip(results.found, results.question)],
                             kind=results.question.map(lambda q: new[q]["kind"]))
    fig, axes = plt.subplots(2, 3, figsize=(10, 8.0))
    fig.subplots_adjust(left=0.2, right=0.96, top=0.85, bottom=0.03, wspace=0.16, hspace=0.3)
    for n, (ax, (kind, title)) in enumerate(zip(axes.flat, KINDS.items())):
        means = (results if kind == "all" else results[results.kind == kind]).groupby("system").share.mean()
        for i, (system, (_, colour)) in enumerate(SYSTEMS.items()):
            ax.barh(i, means[system], height=0.6, color=colour)
            ax.text(means[system] + 2, i, f"{means[system]:.0f}%", va="center", size=10)
        ax.set(xlim=(0, 122), ylim=(len(SYSTEMS) - 0.4, -0.6), xticks=[])
        ax.set_yticks(range(len(SYSTEMS)), [name for name, _ in SYSTEMS.values()] if n % 3 == 0 else [""] * len(SYSTEMS))
        count = sum(kind in ("all", q["kind"]) for q in new.values())
        ax.set_title(f"{title} ({count})", loc="left", size=11, weight="bold")
        bare(ax, "left")
    heading(fig, "Share of the expected facts found", f"{len(new)} new questions, "
            f"{results.repeat.max()} runs each. The number of questions is in brackets.")
    fig.savefig(OUT / "facts-found.png")


def cost_chart(results: pd.DataFrame) -> None:
    results = results.assign(tokens=results.tokens_in + results.tokens_out)
    fig, axes = plt.subplots(1, 2, figsize=(10, 6.0))
    fig.subplots_adjust(left=0.2, right=0.95, top=0.8, bottom=0.04, wspace=0.18)
    for ax, column, title, digits in zip(axes, ["seconds", "tokens"], ["Seconds", "LLM tokens, in and out"], [1, 0]):
        means = results.groupby("system")[column].mean()
        for i, (system, (_, colour)) in enumerate(SYSTEMS.items()):
            ax.barh(i, means[system], height=0.5, color=colour)
            ax.text(means[system] + means.max() * 0.02, i, f"{means[system]:,.{digits}f}", va="center")
        ax.set(xlim=(0, means.max() * 1.15), ylim=(len(SYSTEMS) - 0.4, -0.6), xticks=[])
        ax.set_yticks(range(len(SYSTEMS)), [n for n, _ in SYSTEMS.values()] if ax is axes[0] else [""] * len(SYSTEMS))
        ax.set_title(title, loc="left", size=11, weight="bold")
        bare(ax, "left")
    heading(fig, "Time and tokens per question", "Average over all questions and runs. Time includes starting the program.")
    fig.savefig(OUT / "cost-per-question.png")


def contextual_chart(results: pd.DataFrame, questions: list[dict]) -> None:
    """Each system on the plain and the contextual index, new questions only."""
    new = {q["id"]: q for q in questions if q["set"] == "new"}
    results = results[results.question.isin(new)]
    results = results.assign(share=[100 * len(f) / len(new[q]["facts"]) for f, q in zip(results.found, results.question)],
                             kind=results.question.map(lambda q: new[q]["kind"]))
    fig, axes = plt.subplots(1, 2, figsize=(10, 5.2))
    fig.subplots_adjust(left=0.18, right=0.96, top=0.7, bottom=0.04, wspace=0.16)
    for ax, kind in zip(axes, ["all", "cross"]):
        means = (results if kind == "all" else results[results.kind == kind]).groupby("system").share.mean()
        for i, system in enumerate(CONTEXTUAL):
            for j, (suffix, (_, colour)) in enumerate(INDEXES.items()):
                value = means[system + suffix]
                ax.barh(i + (j - 0.5) * 0.36, value, height=0.32, color=colour)
                ax.text(value + 2, i + (j - 0.5) * 0.36, f"{value:.0f}%", va="center", size=10)
        ax.set(xlim=(0, 122), ylim=(len(CONTEXTUAL) - 0.4, -0.6), xticks=[])
        ax.set_yticks(range(len(CONTEXTUAL)), [SYSTEMS[s][0] for s in CONTEXTUAL] if ax is axes[0] else [""] * len(CONTEXTUAL))
        count = sum(kind in ("all", q["kind"]) for q in new.values())
        ax.set_title(f"{KINDS[kind]} ({count})", loc="left", size=11, weight="bold")
        bare(ax, "left")
    heading(fig, "Contextual retrieval: the same systems on a second index",
            f"Share of the expected facts found. {len(new)} new questions, {results.repeat.max()} runs each.")
    fig.legend(handles=[Line2D([], [], marker="s", ls="", ms=9, color=c, label=n) for n, c in INDEXES.values()],
               loc="upper left", bbox_to_anchor=(0.012, 1 - 0.8 / 5.2), ncols=2, frameon=False, handletextpad=0.2)
    fig.savefig(OUT / "contextual-index.png")


def draw_graph(name: str, title: str, subtitle: str, labels: list[str], papers: list[set], edges: list[tuple],
               line_alpha: float, pull: float) -> None:
    """Force-directed picture of the largest connected part, coloured by paper."""
    graph = ig.Graph(n=len(labels), edges=edges).simplify()
    graph.vs["label"], graph.vs["papers"] = labels, papers
    whole = graph.vcount()
    graph = graph.connected_components().giant()
    np.random.seed(1)
    start = np.random.rand(graph.vcount(), 2).tolist()
    xy = np.array(graph.layout_fruchterman_reingold(niter=1500, seed=start).coords)
    xy -= np.median(xy, axis=0)
    # Pull in the sparse fringe so the middle is readable.
    radius = np.linalg.norm(xy, axis=1, keepdims=True) + 1e-9
    xy = xy / radius * radius ** pull
    degree = np.array(graph.degree())
    fig = plt.figure(figsize=(10, 9.4))
    ax = fig.add_axes([0.01, 0.01, 0.98, 0.85])
    ax.add_collection(LineCollection([xy[list(e.tuple)] for e in graph.es], colors=SOFT, linewidths=0.5, alpha=line_alpha))
    colours = [SHARED if len(p) > 1 else PAPERS[next(iter(p))] for p in graph.vs["papers"]]
    order = np.argsort(-degree)  # small nodes on top
    ax.scatter(*xy[order].T, s=12 + 3.2 * degree[order], c=[colours[i] for i in order], edgecolors="white", linewidths=0.7, zorder=2)
    ax.autoscale_view()
    ax.set_aspect("equal", adjustable="datalim")
    ax.axis("off")
    fig.canvas.draw()
    taken = []
    for i in order:  # name the best-connected nodes, where there is room
        for shift in (0, -16, 16):  # on the node, else just below or above it
            text = ax.annotate(graph.vs[int(i)]["label"], xy[i], (0, shift), textcoords="offset points", ha="center",
                               va="center", size=8 + min(degree[i], 120) / 25, zorder=3, weight="bold",
                               path_effects=[withStroke(linewidth=2.5, foreground="white")])
            box = text.get_window_extent().padded(4)
            if not any(box.overlaps(other) for other in taken):
                taken.append(box)
                break
            text.remove()
        if len(taken) == 24:
            break
    heading(fig, title, f"{subtitle} Showing the {graph.vcount()} of {whole:,} that join up. Bigger means more links.")
    key = [*PAPERS.items(), ("In more than one paper", SHARED)]
    fig.legend(handles=[Line2D([], [], marker="o", ls="", ms=8, color=c, label=n.removesuffix(" paper") if c != SHARED else n) for n, c in key],
               loc="upper left", bbox_to_anchor=(0.012, 1 - 0.8 / 9.4), ncols=4, frameon=False, handletextpad=0.2)
    fig.savefig(OUT / name)


def lazy_graph() -> None:
    out = ROOT / "lazygraphrag/output"
    units = pd.read_parquet(out / "text_units.parquet").set_index("id")
    docs = pd.read_parquet(out / "documents.parquet").set_index("id")
    source = units.document_id.map(docs.title).str.removesuffix(".txt")
    entities = pd.read_parquet(out / "entities.parquet")
    links = pd.read_parquet(out / "relationships.parquet")
    place = {t: i for i, t in enumerate(entities.title)}
    draw_graph("lazygraphrag-graph.png", "LazyGraphRAG-style graph: noun phrases that appear together",
               "No LLM used.", entities.title.str.lower().tolist(),
               [{source[u] for u in ids if u in source.index} for ids in entities.text_unit_ids],
               [(place[a], place[b]) for a, b in zip(links.source, links.target)], 0.07, 0.8)


def hippo_graph() -> None:
    index = next((ROOT / "hipporag2/index").glob("*/graph.pickle"))
    graph = pickle.loads(index.read_bytes())
    meta = json.loads((index.parent / "chunk_metadata.json").read_text())
    papers = defaultdict(set)
    for edge in graph.es:
        a, b = graph.vs[edge.source], graph.vs[edge.target]
        for chunk, phrase in ((a, b), (b, a)):
            if chunk["name"].startswith("chunk-") and phrase["name"].startswith("entity-"):
                papers[phrase.index].add(source_of(meta, chunk["name"]))
    keep = [v.index for v in graph.vs if papers[v.index]]
    place = {v: i for i, v in enumerate(keep)}
    draw_graph("hipporag2-graph.png", "HippoRAG 2 graph: facts pulled out by an LLM",
               "Links are facts and near-synonyms.", [graph.vs[v]["content"] for v in keep], [papers[v] for v in keep],
               [(place[e.source], place[e.target]) for e in graph.es if e.source in place and e.target in place], 0.22, 0.6)


def source_of(meta: dict, chunk: str) -> str:
    return meta[chunk]["source"]


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    lazy_graph()
    hippo_graph()
    saved = ROOT / "eval/results.json"
    if saved.exists():
        data = pd.DataFrame(json.loads(saved.read_text()))
        questions = json.loads((ROOT / "eval/questions.json").read_text())
        main = data[data.system.isin(SYSTEMS)]
        facts_chart(main, questions)
        cost_chart(main)
        contextual_chart(data, questions)
