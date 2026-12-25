"""Quality checks of the laureate pairs. Needs the output of prepare_data.py; prints its results.

1. Do both sources of the dataset (records and authorship table) agree?
2. Are the strongest pairs long partnerships, large teams or duplicate records?
3. How much of the joint work depends on shared prizes, large teams and duplicate titles?
4. Which records have doubtful dates?
"""

import pandas as pd

from common import PAIR, load_derived, load_laureates, read_large_table, read_table

SMALL_TEAM = 10
BINS, LABELS = [1, 2, 3, 6, 11, 50, float("inf")], ["1", "2", "3-5", "6-10", "11-49", "50 or more"]


def compare_sources(records):
    owner = read_table("laureate_openalex_matching").set_index("openalex_author_id").nobel_laureate_id
    rows = read_large_table(
        "work_authorship", ["openalex_work_id", "openalex_author_id"], lambda part: part.openalex_author_id.isin(owner.index)
    )
    rows = rows.assign(laureate_id=rows.openalex_author_id.map(owner))[["laureate_id", "openalex_work_id"]].drop_duplicates()
    both = records[["laureate_id", "openalex_work_id"]].merge(rows, how="outer", indicator=True)
    print(
        "Laureate-work records in both sources / only records / only authorship table:",
        *both._merge.value_counts().reindex(["both", "left_only", "right_only"]).tolist(),
    )


def co_recipients():
    prizes = read_table("award_info")[["nobel_laureate_id", "award_year", "category_id"]]
    pairs = prizes.merge(prizes, on=["award_year", "category_id"], suffixes=("_1", "_2"))
    pairs = pairs[pairs.nobel_laureate_id_1 < pairs.nobel_laureate_id_2]
    return pd.MultiIndex.from_arrays([pairs.nobel_laureate_id_1, pairs.nobel_laureate_id_2], names=PAIR).unique()


def strongest_pairs(works, names, number=25):
    table = works.groupby(PAIR).agg(
        shared_works=("openalex_work_id", "size"),
        distinct_titles=("title", "nunique"),
        first_year=("publication_year", "min"),
        last_year=("publication_year", "max"),
        active_years=("publication_year", "nunique"),
        median_authors=("authors_on_work", "median"),
        works_with_large_team=("authors_on_work", lambda n: (n > SMALL_TEAM).sum()),
    )
    table["shared_prize"] = table.index.isin(co_recipients())
    table = table.nlargest(number, "shared_works")
    table.index = [f"{names[a]} - {names[b]}" for a, b in table.index]
    return table


def concentration(works):
    """Pairs and joint works by strength, for all works, one work per title, and small teams."""
    versions = {
        "all works": works,
        "each title counted once": works.drop_duplicates(PAIR + ["title"]),
        f"at most {SMALL_TEAM} authors": works[works.authors_on_work <= SMALL_TEAM],
    }
    for name, part in versions.items():
        strength = part.groupby(PAIR).size()
        table = strength.groupby(pd.cut(strength, BINS, labels=LABELS, right=False), observed=False).agg(["size", "sum"])
        print(f"\n{name}: {len(strength):,} pairs, {strength.sum():,} joint works")
        print((100 * table / table.sum()).round(1).rename(columns={"size": "% of pairs", "sum": "% of works"}))


def main():
    laureates, works = load_laureates(), load_derived("pair_works")
    compare_sources(load_derived("records"))

    ids = set(works.openalex_work_id)
    titles = read_large_table("work", ["openalex_work_id", "title"], lambda part: part.openalex_work_id.isin(ids))
    titles = titles.drop_duplicates("openalex_work_id").set_index("openalex_work_id").title.str.lower().str.strip()
    works["title"] = works.openalex_work_id.map(titles).fillna(works.openalex_work_id)

    print("\nStrongest pairs\n", strongest_pairs(works, laureates.name).to_string())
    concentration(works)

    strength, shared = works.groupby(PAIR).size(), co_recipients()
    prize = strength.index.isin(shared)
    print(
        f"\nPairs that shared a prize: {prize.sum()} of {len(strength)} tied pairs, {strength[prize].sum() / strength.sum():.0%} of "
        f"joint works; {prize.sum()} of all {len(shared)} pairs of co-recipients are tied"
    )

    doubtful = works[works.doubtful]
    print(f"\nRecords with doubtful dates: {len(doubtful)} of {len(works)}")
    print(
        doubtful.assign(name_1=doubtful.laureate_id_1.map(laureates.name), name_2=doubtful.laureate_id_2.map(laureates.name))
        .sort_values("publication_year")[["name_1", "name_2", "publication_year", "openalex_work_id"]]
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
