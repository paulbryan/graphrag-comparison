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
SYSTEMS = {"basicrag": ("Basic RAG", "#f2a600"), "lazygraphrag": ("LazyGraphRAG-style", "#257de0"), "hipporag2": ("HippoRAG 2", "#f47230"),
           "agenticrag": ("Agentic RAG", "#00b894")}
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
    fig, ax = plt.subplots(figsize=(10, 7.4))
    fig.subplots_adjust(left=0.27, right=0.93, top=0.83, bottom=0.06)
    for row, q in enumerate(questions):
        for i, (system, (_, colour)) in enumerate(SYSTEMS.items()):
            runs = results[(results.system == system) & (results.question == q["id"])].found.map(len)
            share = 100 * runs.mean() / len(q["facts"])
            y = row + (i - 1.5) * 0.21
            ax.barh(y, share, height=0.18, color=colour)
            ax.text(share + 1.2, y, f"{share:.0f}%", va="center", size=10)
    ax.set_yticks(range(len(questions)), [f"{q['label']}\n({len(q['facts'])} "
                                          f"{'papers' if q['id'] == 'broad' else 'fact' if len(q['facts']) == 1 else 'facts'})"
                                          for q in questions])
    ax.set(xlim=(0, 108), ylim=(len(questions) - 0.5, -0.5))
    ax.set_xticks([0, 25, 50, 75, 100], ["0%", "25%", "50%", "75%", "100%"])
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    bare(ax, "left")
    counts = results.groupby(["system", "question"]).size()
    runs = f"{counts.min()}" if counts.min() == counts.max() else f"{counts.min()} to {counts.max()}"
    heading(fig, "Expected facts found in each answer", f"Average of {runs} runs. "
            "For the last question, the share of the three papers cited.")
    fig.legend(handles=[Line2D([], [], marker="s", ls="", ms=9, color=c, label=n) for n, c in SYSTEMS.values()],
               loc="upper left", bbox_to_anchor=(0.012, 1 - 0.8 / 7.4), ncols=4, frameon=False, handletextpad=0.2)
    fig.savefig(OUT / "facts-found.png")


def cost_chart(results: pd.DataFrame) -> None:
    results = results.assign(tokens=results.tokens_in + results.tokens_out)
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.5))
    fig.subplots_adjust(left=0.18, right=0.95, top=0.65, bottom=0.05, wspace=0.18)
    for ax, column, title, digits in zip(axes, ["seconds", "tokens"], ["Seconds", "LLM tokens, in and out"], [1, 0]):
        means = results.groupby("system")[column].mean()
        for i, (system, (_, colour)) in enumerate(SYSTEMS.items()):
            ax.barh(i, means[system], height=0.5, color=colour)
            ax.text(means[system] + means.max() * 0.02, i, f"{means[system]:,.{digits}f}", va="center")
        ax.set(xlim=(0, means.max() * 1.15), ylim=(3.6, -0.6), xticks=[])
        ax.set_yticks(range(len(SYSTEMS)), [n for n, _ in SYSTEMS.values()] if ax is axes[0] else [""] * len(SYSTEMS))
        ax.set_title(title, loc="left", size=11, weight="bold")
        bare(ax, "left")
    heading(fig, "Time and tokens per question", "Average over all questions and runs. Time includes starting the program.")
    fig.savefig(OUT / "cost-per-question.png")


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
        facts_chart(data, json.loads((ROOT / "eval/questions.json").read_text()))
        cost_chart(data)
