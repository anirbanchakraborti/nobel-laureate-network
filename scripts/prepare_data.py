"""Step 1. From the raw dataset to the list of laureate pairs.

Reads the Figshare dataset (see common.py) and writes
  derived/records.parquet        one row per laureate and work, all types, with year and number of authors
  derived/pair_works.parquet     one row per pair of laureates and joint work
  derived/coauthor_ties.parquet  one row per laureate and coauthor who is not a laureate
  data/nobel_edges.csv           one row per pair of laureates
Usage: python scripts/prepare_data.py [--skip-checks]
"""

import sys

import numpy as np
import pandas as pd

from common import ALLOWED_TYPES, DATA, DERIVED, EXCLUDED_WORKS, MIN_AGE, PAIR
from common import dataset_dir, load_laureates, read_large_table, read_table

EXPECTED = {
    "works": 245_523,
    "works after screening": 222_404,
    "joint works": 6_236,
    "pairs": 1_288,
    "connected laureates": 603,
    "shared works": 6_984,
    "pairs without doubtful dates": 1_221,
    "coauthors": 265_749,
    "coauthor ties": 313_708,
}


def load_records():
    """Laureate-work records. The JSON file has 2.4 GB, so it is read in parts and only four fields are kept."""
    columns = ["laureate_id", "openalex_work_id", "publication_year", "type"]
    parts = pd.read_json(
        dataset_dir() / "json" / "publication_records.json",
        lines=True,
        chunksize=50_000,
        dtype={"laureate_id": str},
        convert_dates=False,
    )
    records = pd.concat((part[columns] for part in parts), ignore_index=True)
    records["laureate_id"] = records.laureate_id.astype(int)
    return records.drop_duplicates(["laureate_id", "openalex_work_id"])


def screen(records):
    """Keep types that stand for joint research and drop the works excluded by hand."""
    excluded = ["https://openalex.org/" + work for work in EXCLUDED_WORKS]
    return records[records.type.isin(ALLOWED_TYPES) & ~records.openalex_work_id.isin(excluded)]


def find_pairs(screened, laureates):
    """Every two laureates on the same work. A date is doubtful if one was under MIN_AGE or already dead."""
    works = screened[["laureate_id", "openalex_work_id", "publication_year", "authors_on_work"]]
    pairs = works.merge(works[["laureate_id", "openalex_work_id"]], on="openalex_work_id", suffixes=("_1", "_2"))
    pairs = pairs[pairs.laureate_id_1 < pairs.laureate_id_2].reset_index(drop=True)
    younger_born = np.fmax(pairs.laureate_id_1.map(laureates.birth_year), pairs.laureate_id_2.map(laureates.birth_year))
    first_death = np.fmin(pairs.laureate_id_1.map(laureates.death_year), pairs.laureate_id_2.map(laureates.death_year))
    year = pairs.publication_year
    pairs["doubtful"] = (year - younger_born < MIN_AGE) | (year > first_death)
    return pairs


def make_edges(pairs, laureates):
    edges = (
        pairs.assign(dated=~pairs.doubtful)
        .groupby(PAIR)
        .dated.agg(shared_works="size", works_without_doubtful_dates="sum")
        .reset_index()
    )
    for i in (1, 2):
        edges[f"name_{i}"] = edges[f"laureate_id_{i}"].map(laureates.name)
        edges[f"field_{i}"] = edges[f"laureate_id_{i}"].map(laureates.field)
    return edges


def main(check=True):
    DERIVED.mkdir(parents=True, exist_ok=True)
    laureates = load_laureates()
    records = load_records()

    # authorship table: the same person can appear in several rows of a work, once per institution
    works = set(records.openalex_work_id)
    authors = (
        read_large_table(
            "work_authorship", ["openalex_work_id", "openalex_author_id"], lambda part: part.openalex_work_id.isin(works)
        )
        .dropna()
        .drop_duplicates()
    )
    records["authors_on_work"] = records.openalex_work_id.map(authors.groupby("openalex_work_id").size())
    screened = screen(records)
    records["screened"] = records.index.isin(screened.index)

    pairs = find_pairs(screened, laureates)
    edges = make_edges(pairs, laureates)

    # coauthors who are not laureates, on the same screened works
    profiles = set(read_table("laureate_openalex_matching").openalex_author_id)
    others = authors[authors.openalex_work_id.isin(set(screened.openalex_work_id)) & ~authors.openalex_author_id.isin(profiles)]
    ties = (
        others.merge(screened[["laureate_id", "openalex_work_id"]], on="openalex_work_id")
        .groupby(["openalex_author_id", "laureate_id"])
        .size()
        .rename("shared_works")
        .reset_index()
    )

    found = {
        "works": records.openalex_work_id.nunique(),
        "works after screening": screened.openalex_work_id.nunique(),
        "joint works": pairs.openalex_work_id.nunique(),
        "pairs": len(edges),
        "connected laureates": pd.concat([edges.laureate_id_1, edges.laureate_id_2]).nunique(),
        "shared works": int(edges.shared_works.sum()),
        "pairs without doubtful dates": int((edges.works_without_doubtful_dates > 0).sum()),
        "coauthors": ties.openalex_author_id.nunique(),
        "coauthor ties": len(ties),
    }
    for name, value in found.items():
        note = "" if value == EXPECTED[name] else f"   (paper: {EXPECTED[name]:,})"
        print(f"{name:30s}{value:>10,}{note}")
    if check and found != EXPECTED:
        raise SystemExit("The counts differ from the paper, so nothing was written. Use --skip-checks to write anyway.")

    records.to_parquet(DERIVED / "records.parquet")
    pairs.to_parquet(DERIVED / "pair_works.parquet")
    ties.to_parquet(DERIVED / "coauthor_ties.parquet")
    edges.to_csv(DATA / "nobel_edges.csv", index=False)


if __name__ == "__main__":
    main(check="--skip-checks" not in sys.argv)
