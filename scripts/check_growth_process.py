"""Optional. Does a process of preferential repetition explain the joint works per pair? (Sec. 5.2)

Process of Simon (1955): joint works are added one at a time. A work starts a new pair with probability
rho = pairs / works, otherwise it goes to an existing pair with probability proportional to the works of that pair.
This concerns the works of a pair. It is not the preferential attachment of Barabasi and Albert, which concerns the
number of partners. The process is compared with the data and with an alternative without any feedback, in which every
pair has a constant probability q of ending after each work. If q is distributed as U**(1 / beta), with U uniform and
beta = 1 / (1 - rho), both have the same expected distribution. Prints its results.
"""

import json
import os

import numpy as np
import pandas as pd
from numba import njit
from scipy.stats import spearmanr

from common import DATA

RUNS = int(os.environ.get("NS", 10000))


@njit
def preferential(pairs, works, seed):
    """Works per pair, in the order in which the pairs started."""
    np.random.seed(seed)
    owner, count = np.zeros(works, np.int64), np.zeros(pairs, np.int64)
    count[0], started = 1, 1
    for t in range(1, works):
        if np.random.random() * (works - t) < pairs - started:
            j = started
            started += 1
        else:
            j = owner[np.random.randint(t)]
        owner[t] = j
        count[j] += 1
    return count


def describe(count):
    ordered = np.sort(count)[::-1]
    return {
        "one work (%)": 100 * np.mean(count == 1),
        "10 or more (%)": 100 * np.mean(count >= 10),
        "50 or more (%)": 100 * np.mean(count >= 50),
        "largest": ordered[0],
        "share of the 12 largest (%)": 100 * ordered[:12].sum() / ordered.sum(),
    }


def ranges(samples):
    return (
        pd.DataFrame([describe(s) for s in samples]).quantile([0.5, 0.025, 0.975]).T.set_axis(["median", "2.5%", "97.5%"], axis=1)
    )


def main():
    works = np.array(json.loads((DATA / "pair_weights.json").read_text()))
    pairs, total = len(works), int(works.sum())
    beta = 1 / (1 - pairs / total)
    process = [preferential(pairs, total, seed) for seed in range(RUNS)]
    rng = np.random.default_rng(1)
    constant = [rng.geometric(rng.random(pairs) ** (1 / beta)) for _ in range(RUNS)]
    print("Data\n", pd.Series(describe(works)).round(2).to_string())
    print("\nPreferential repetition\n", ranges(process).round(2).to_string())
    print("\nNo feedback, pairs differ\n", ranges(constant).round(2).to_string())

    order = [spearmanr(np.arange(pairs), count)[0] for count in process[:1000]]
    edges = pd.read_csv(DATA / "nobel_edges.csv")
    edges = edges[edges.works_without_doubtful_dates > 0]
    year = pd.read_csv(DATA / "laureates.csv").set_index("id").award_year
    first = np.minimum(edges.laureate_id_1.map(year), edges.laureate_id_2.map(year))
    print(f"\nRank correlation of works with the order in which pairs start, process: {np.mean(order):.2f}")
    print(
        f"Rank correlation of works with the earlier award year, data: {spearmanr(first, edges.works_without_doubtful_dates)[0]:.2f}"
    )


if __name__ == "__main__":
    main()
