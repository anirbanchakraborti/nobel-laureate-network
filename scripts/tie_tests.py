"""Step 5. Two tests of the ties against chance. Writes data/tie_tests.json.

1. Weak ties: size of the largest component when only ties with a minimum number of joint works are kept. The numbers
   of joint works are shuffled over the ties, (a) over all ties and (b) only among ties between the same two fields.
2. Shared characteristics: percentage of ties whose laureates share a characteristic, compared with networks in which
   ties are exchanged but every laureate keeps the number of partners (A), and also the ties between combinations of
   field and 20-year period of award are kept (C). Laureates honored up to 2016; shared prizes are left out.
"""

import json
import os

import igraph as ig
import numpy as np
import pandas as pd
from numba import njit

from common import DATA, FIELDS, PAIR

NREP = int(os.environ.get("NREP", 5000))
SEED = 20261226
LEVELS = range(2, 7)


def interval(values):
    """Median and central 95% range."""
    return [float(v) for v in np.percentile(values, [50, 2.5, 97.5])]


def largest(ends, number):
    return max(ig.Graph(n=number, edges=ends.tolist()).connected_components().sizes())


def shuffle_within(works, groups, rng):
    result = works.copy()
    for members in groups:
        result[members] = rng.permutation(works[members])
    return result


def weak_ties(edges, field):
    ids, ends = np.unique(edges[PAIR].to_numpy(), return_inverse=True)
    ends = ends.reshape(-1, 2)
    works = edges.works_without_doubtful_dates.to_numpy()
    fields = np.sort(field.loc[ids].map(FIELDS.index).to_numpy()[ends], axis=1)
    block = fields[:, 0] * 4 + fields[:, 1]
    natural = (fields < 3).all(axis=1)
    rng = np.random.default_rng(SEED)

    def compare(keep, blocks):
        e, w = ends[keep], works[keep]
        groups = [np.where(blocks[keep] == b)[0] for b in np.unique(blocks[keep])]
        samples = [shuffle_within(w, groups, rng) for _ in range(NREP)]
        table = {}
        for level in LEVELS:
            observed, chance = largest(e[w >= level], len(ids)), np.array([largest(e[s >= level], len(ids)) for s in samples])
            table[level] = {
                "observed": observed,
                "chance": interval(chance),
                "p": float((1 + (chance <= observed).sum()) / (NREP + 1)),
            }
        return {"all_ties": largest(e, len(ids)), "ties": len(e), "levels": table}

    everything, one = np.ones(len(ends), bool), np.zeros(len(ends), int)
    return {
        "shuffled": compare(everything, one),
        "shuffled_within_fields": compare(everything, block),
        "without_economics": compare(natural, one),
    }


@njit
def exchange(ends, kind, attempts, seed, number):
    """Exchange partners between random ties. kind: class of every laureate; the ties between classes are preserved."""
    np.random.seed(seed)
    e = ends.copy()
    tied = np.zeros((number, number), np.bool_)
    for a, b in e:
        tied[a, b] = tied[b, a] = True
    for _ in range(attempts):
        i, j = np.random.randint(len(e)), np.random.randint(len(e))
        a, b = e[i]
        c, d = e[j]
        if np.random.random() < 0.5:
            c, d = d, c
        if a == c or a == d or b == c or b == d or tied[a, d] or tied[c, b]:
            continue
        if kind[a] != kind[c] and kind[b] != kind[d]:
            continue
        tied[a, b] = tied[b, a] = tied[c, d] = tied[d, c] = False
        tied[a, d] = tied[d, a] = tied[c, b] = tied[b, c] = True
        e[i, 0], e[i, 1], e[j, 0], e[j, 1] = a, d, c, b
    return e


def shared_characteristics(edges, laureates):
    people = laureates[laureates.award_year <= 2016]
    ties = edges[edges.laureate_id_1.isin(people.index) & edges.laureate_id_2.isin(people.index)]
    total = len(ties)
    a, b = people.loc[ties.laureate_id_1], people.loc[ties.laureate_id_2]
    same_prize = (a.field.to_numpy() == b.field.to_numpy()) & (a.award_year.to_numpy() == b.award_year.to_numpy())
    ties = ties[~same_prize]
    ids, ends = np.unique(ties[PAIR].to_numpy(), return_inverse=True)
    ends = ends.reshape(-1, 2)
    people = people.loc[ids]
    year, field = people.award_year.to_numpy(), people.field.map(FIELDS.index).to_numpy()
    country, birth = people.award_country.fillna("").to_numpy(), people.birth_country.fillna("").to_numpy()
    institution = [set(x.split("|")) - {""} for x in people.award_institution.fillna("")]

    def shares(e):
        i, j = e.T
        return [
            100 * float(np.mean(x))
            for x in (
                field[i] == field[j],
                abs(year[i] - year[j]) <= 10,
                (country[i] == country[j]) & (country[i] != ""),
                [bool(institution[p] & institution[q]) for p, q in e],
                (birth[i] == birth[j]) & (birth[i] != ""),
            )
        ]

    names = ["field", "award_within_10_years", "award_country", "award_institution", "birth_country"]
    result = {"ties_up_to_2016": total, "ties": len(ends), "observed": dict(zip(names, shares(ends)))}
    attempts = 100 * len(ends)
    for name, kind in {"A": np.zeros(len(ids), int), "C": field * 10 + (year - 1901) // 20}.items():
        sample = np.array([shares(exchange(ends, kind, attempts, SEED + r, len(ids))) for r in range(min(NREP, 1000))])
        result[name] = {n: interval(sample[:, k]) for k, n in enumerate(names)}
    return result


def main():
    edges = pd.read_csv(DATA / "nobel_edges.csv")
    edges = edges[edges.works_without_doubtful_dates > 0]
    laureates = pd.read_csv(DATA / "laureates.csv").set_index("id")
    result = {"weak_ties": weak_ties(edges, laureates.field), "characteristics": shared_characteristics(edges, laureates)}
    (DATA / "tie_tests.json").write_text(json.dumps(result, indent=1))
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
