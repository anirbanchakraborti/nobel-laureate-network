"""Optional. Analyses that support the paper but are not reported in it. Prints its results.

1. Entropy of the number of partners, against random networks with the same number of ties
2. Evenness of the joint works over the partners, against shuffled works
3. Stability of the communities and their agreement with the prize fields
4. Share of tied pairs by field, for laureates honored at most 20 years apart
With the output of prepare_data.py also:
5. Growth of the network by decade        6. Results for works with at most 10 authors
All use the 1,288 ties, including those that rest on doubtful dates.
"""

import networkx as nx
import numpy as np
import pandas as pd
from sklearn.metrics import normalized_mutual_info_score as nmi

from common import DATA, DERIVED, PAIR, load_derived

SMALL_TEAM = 10


def degree_entropy(graph):
    share = pd.Series(dict(graph.degree())).value_counts(normalize=True)
    return -(share * np.log2(share)).sum()


def random_networks(graph, number):
    return (nx.gnm_random_graph(len(graph), graph.number_of_edges(), seed=seed) for seed in range(number))


def partner_entropy(graph):
    random = [degree_entropy(g) for g in random_networks(graph, 100)]
    print(
        f"1. Entropy of the number of partners: {degree_entropy(graph):.3f} bits; random networks {np.mean(random):.3f} "
        f"({min(random):.3f}-{max(random):.3f})"
    )


def partner_evenness(edges, runs=1000):
    """1 if a laureate shares the same number of works with every partner, near 0 if one partner dominates."""
    ends = np.r_[edges.laureate_id_1, edges.laureate_id_2]
    laureate, code = np.unique(ends, return_inverse=True)
    partners = np.bincount(code)

    def evenness(works):
        works = np.tile(works, 2)
        p = works / np.bincount(code, works)[code]
        return np.bincount(code, -p * np.log2(p))[partners > 1] / np.log2(partners[partners > 1])

    rng, works = np.random.default_rng(42), edges.shared_works.to_numpy(float)
    shuffled = np.array([evenness(rng.permutation(works)).mean() for _ in range(runs)])
    low, high = np.percentile(shuffled, [2.5, 97.5])
    print(
        f"2. Evenness over partners ({(partners > 1).sum()} laureates): {evenness(works).mean():.3f}; "
        f"shuffled works {shuffled.mean():.3f} ({low:.3f}-{high:.3f})"
    )


def find_communities(graph, field, seed=42, weight=None):
    groups = nx.community.louvain_communities(graph, seed=seed, weight=weight)
    label = {n: i for i, members in enumerate(groups) for n in members}
    return (
        len(groups),
        nx.community.modularity(graph, groups, weight=weight),
        nmi([field[n] for n in label], list(label.values())),
    )


def community_stability(graph, field):
    runs = pd.DataFrame([find_communities(graph, field, seed) for seed in range(10)], columns=["communities", "Q", "NMI"])
    print("3. Communities in ten runs, with modularity Q and agreement with prize fields (NMI)")
    print(runs.agg(["min", "median", "max"]).round(3).to_string())


def field_density(edges, laureates, max_gap=20):
    ids, year, field = laureates.id.to_numpy(), laureates.award_year.to_numpy(), laureates.field.to_numpy()
    i, j = np.triu_indices(len(ids), 1)
    near = abs(year[i] - year[j]) <= max_gap
    i, j = i[near], j[near]
    tied = set(map(frozenset, edges[PAIR].to_numpy()))
    pairs = pd.DataFrame(
        {
            "fields": [" | ".join(sorted(p)) for p in zip(field[i], field[j])],
            "tied": [frozenset(p) in tied for p in zip(ids[i], ids[j])],
        }
    )
    table = pairs.groupby("fields").tied.agg(pairs="size", tied="sum")
    table["percent"] = (100 * table.tied / table.pairs).round(2)
    print(f"4. Pairs honored at most {max_gap} years apart\n{table.to_string()}")


def growth_by_decade(works, laureates):
    """A tie counts from the first joint work, once both laureates have received a prize."""
    year = laureates.set_index("id").award_year
    first = works.groupby(PAIR).publication_year.min().reset_index()
    first["from"] = np.maximum(first.publication_year, np.maximum(first.laureate_id_1.map(year), first.laureate_id_2.map(year)))
    rows = []
    for decade in range(1900, 2030, 10):
        graph = nx.from_pandas_edgelist(first[first["from"] <= decade + 9], *PAIR)
        graph.add_nodes_from(year.index[year <= decade + 9])
        rows.append(
            {
                "decade": decade,
                "laureates": len(graph),
                "ties": graph.number_of_edges(),
                "connected": sum(k > 0 for _, k in graph.degree()),
                "largest": max(map(len, nx.connected_components(graph))),
                "entropy": degree_entropy(graph),
                "entropy_random": np.mean([degree_entropy(g) for g in random_networks(graph, 30)]),
            }
        )
    print("5. Network at the end of each decade\n" + pd.DataFrame(rows).round(3).to_string(index=False))


def robustness(works, field):
    versions = {
        "all ties": works,
        "no doubtful dates": works[~works.doubtful],
        f"at most {SMALL_TEAM} authors": works[works.authors_on_work <= SMALL_TEAM],
    }
    rows = []
    for name, part in versions.items():
        ties = part.groupby(PAIR).size().rename("weight").reset_index()
        graph = nx.from_pandas_edgelist(ties, *PAIR, edge_attr="weight")
        number, q, agreement = find_communities(graph, field)
        rows.append(
            {
                "version": name,
                "ties": len(ties),
                "laureates": len(graph),
                "largest": max(map(len, nx.connected_components(graph))),
                "cross_field_percent": round(100 * np.mean([field[a] != field[b] for a, b in graph.edges]), 1),
                "communities": number,
                "Q": round(q, 3),
                "NMI": round(agreement, 3),
            }
        )
    print("6. Other definitions of a tie\n" + pd.DataFrame(rows).to_string(index=False))


def main():
    edges, laureates = pd.read_csv(DATA / "nobel_edges.csv"), pd.read_csv(DATA / "laureates.csv")
    field = laureates.set_index("id").field
    graph = nx.from_pandas_edgelist(edges, *PAIR, edge_attr="shared_works")
    everyone = graph.copy()
    everyone.add_nodes_from(laureates.id)
    partner_entropy(everyone)
    partner_evenness(edges)
    community_stability(graph, field)
    field_density(edges, laureates)
    if (DERIVED / "pair_works.parquet").exists():
        works = load_derived("pair_works")
        growth_by_decade(works, laureates)
        robustness(works, field)
    else:
        print("5 and 6 need the output of prepare_data.py and were skipped.")


if __name__ == "__main__":
    main()
