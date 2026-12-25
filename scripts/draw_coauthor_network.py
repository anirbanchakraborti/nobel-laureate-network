"""Step 7. Fig. 1: laureates, their ties, and all other coauthors.

Needs derived/coauthor_ties.parquet from prepare_data.py and writes figs/fig_ego_network.pdf.
Laureates with a tie are placed by a force-directed layout that starts from one sector per field; laureates
without a tie are on the outer ring. A coauthor of one laureate lies in a cloud around that laureate, a coauthor
of several laureates at their weighted center.
"""

import matplotlib
import networkx as nx
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D

from common import COLORS, CROSS_COLOR, DATA, FIELDS, PAIR, ROOT, load_derived, load_laureates

SECTORS = dict(zip(FIELDS, np.deg2rad([-40, 40, 140, -140])))
RING = 1.24
SEED = 42


def polar(radius, angle):
    return np.stack([radius * np.cos(angle), radius * np.sin(angle)], axis=-1)


def place_laureates(edges, field, rng):
    """Positions of all laureates. The connected ones fill the unit circle."""
    graph = nx.Graph()
    connected = sorted(set(edges[PAIR].to_numpy().ravel()))
    graph.add_nodes_from(connected)
    for a, b, works in edges[[*PAIR, "shared_works"]].itertuples(index=False):
        same = field[a] == field[b]
        graph.add_edge(a, b, weight=1.2 + 0.65 * np.log1p(works) if same else 0.18 + 0.12 * np.log1p(works))
    start = {n: polar(rng.uniform(0.55, 0.9), SECTORS[field[n]] + rng.normal(0, 0.35)) for n in connected}
    layout = nx.spring_layout(graph, pos=start, weight="weight", k=0.13, iterations=140, seed=SEED)
    xy = np.array([layout[n] for n in connected])
    xy -= xy.mean(axis=0)
    xy /= np.linalg.norm(xy, axis=1).max()
    position = dict(zip(connected, xy))
    for name, center in SECTORS.items():
        isolated = [n for n in field.index[field == name] if n not in position]
        span = min(np.deg2rad(62), np.deg2rad(2.2 * len(isolated)))
        position.update(zip(isolated, polar(RING, np.linspace(center - span / 2, center + span / 2, len(isolated)))))
    return position


def place_coauthors(ties, position, rng):
    """Position of every coauthor, number of laureates per coauthor, and the coauthor number of every tie."""
    code, authors = pd.factorize(ties.openalex_author_id)
    ends = np.array([position[i] for i in ties.laureate_id])
    weight = ties.shared_works.to_numpy(float)
    center = np.stack([np.bincount(code, weight * ends[:, k]) for k in (0, 1)], axis=1) / np.bincount(code, weight)[:, None]
    partners = np.bincount(code)
    single = partners == 1
    owner = ties.laureate_id.groupby(code).first()
    crowd = np.log1p(owner.map(owner[single].value_counts()).fillna(0).to_numpy())
    crowd = crowd / max(crowd.max(), 1)
    distance = np.linalg.norm(center, axis=1, keepdims=True)
    outward = np.where(distance > 1e-6, center / np.maximum(distance, 1e-6), [[1.0, 0.0]])
    radius = np.where(single, 0.018 + 0.058 * crowd, 0.015) * np.sqrt(rng.random(len(authors)))
    shift = np.where(single, 0.025 * crowd, 0)[:, None] * outward
    return center + shift + polar(radius, rng.uniform(0, 2 * np.pi, len(authors))), partners, code, ends


def arcs(edges, position, bend, points=14):
    """Ties as curved lines (quadratic Bezier curves)."""
    t = np.linspace(0, 1, points)[:, None]
    lines = []
    for a, b in edges[PAIR].to_numpy():
        p, q = position[a], position[b]
        control = (p + q) / 2 + bend * np.array([p[1] - q[1], q[0] - p[0]])
        lines.append((1 - t) ** 2 * p + 2 * (1 - t) * t * control + t**2 * q)
    return lines


def main():
    edges, ties, field = pd.read_csv(DATA / "nobel_edges.csv"), load_derived("coauthor_ties"), load_laureates().field
    rng = np.random.default_rng(SEED)
    position = place_laureates(edges, field, rng)
    xy, partners, code, ends = place_coauthors(ties, position, rng)
    works = (
        pd.concat([edges.set_index(key).shared_works for key in PAIR]).groupby(level=0).sum().reindex(field.index, fill_value=0)
    )

    plt.rcParams.update({"font.family": "serif", "font.size": 9.5, "pdf.fonttype": 42})
    fig, ax = plt.subplots(figsize=(6.5, 6.9))
    # the many gray marks are stored as an image inside the PDF, everything else as vectors
    ax.add_collection(
        LineCollection(
            np.stack([ends, xy[code]], axis=1),
            colors="#A0A8B0",
            linewidths=0.09 + 0.06 * np.log2(ties.shared_works),
            alpha=float(np.clip(2500 / len(ties), 0.015, 0.25)),
            zorder=1,
            rasterized=True,
        )
    )
    single = partners == 1
    ax.scatter(*xy[single].T, s=0.17, c="#C4CBD2", alpha=0.45, linewidths=0, zorder=2, rasterized=True)
    ax.scatter(*xy[~single].T, s=0.44, c="#5C6B7A", alpha=0.55, linewidths=0, zorder=3, rasterized=True)
    cross = edges.field_1 != edges.field_2
    for part, bend, color, scale in ((edges[~cross], 0.08, None, 0.6), (edges[cross], 0.16, CROSS_COLOR, 0.7)):
        ax.add_collection(
            LineCollection(
                arcs(part, position, bend),
                colors=color or part.field_1.map(COLORS).tolist(),
                alpha=0.7,
                zorder=4,
                linewidths=scale * (0.2 + 0.15 * np.sqrt(part.shared_works)),
            )
        )
    ax.scatter(
        *np.array([position[n] for n in field.index]).T,
        s=0.33 * (8 + 4 * np.sqrt(works)),
        c=field.map(COLORS),
        edgecolors="white",
        linewidths=0.4,
        zorder=5,
    )
    for name, angle in SECTORS.items():
        x, y = polar(1.40, angle)
        ax.text(
            x,
            y,
            name.replace("or ", "or\n").replace("Economic ", "Economic\n"),
            color=COLORS[name],
            fontweight="bold",
            fontsize=11,
            ha="left" if x > 0 else "right",
            va="center",
        )
    dot = {"marker": "o", "ls": ""}
    keys = [Line2D([], [], color=COLORS[name], label=name, **dot) for name in FIELDS] + [
        Line2D([], [], color=CROSS_COLOR, lw=1.8, label="Tie between laureates of two fields"),
        Line2D([], [], color="#5C6B7A", ms=5, label=f"Coauthor of two or more laureates ({(~single).sum():,})", **dot),
        Line2D([], [], color="#C4CBD2", ms=5, label=f"Coauthor of one laureate ({single.sum():,})", **dot),
    ]
    ax.legend(handles=keys, loc="upper center", bbox_to_anchor=(0.5, 0), ncol=2, fontsize=8.6, frameon=False)
    ax.set(xlim=(-1.58, 1.58), ylim=(-1.35, 1.35), aspect="equal")
    ax.axis("off")
    (ROOT / "figs").mkdir(exist_ok=True)
    fig.savefig(ROOT / "figs" / "fig_ego_network.pdf", bbox_inches="tight", dpi=600)


if __name__ == "__main__":
    main()
