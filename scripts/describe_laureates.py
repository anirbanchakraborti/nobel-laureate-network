"""Step 2. Timing, age, places of study and migration, from the raw dataset.

Needs the output of prepare_data.py. Writes the tables timing_by_field, age_profile, age_by_award_status,
education_top25, migration_routes and migration_by_decade to data/.
"""

import re
import unicodedata

import numpy as np
import pandas as pd

from common import DATA, FIELDS, PAIR, load_derived, load_laureates, read_table

HISTORICAL_NAMES = {"Prussia": "Germany", "Scotland": "United Kingdom", "United States": "USA", "USSR": "Russia"}
ENGLISH_NAMES = {
    "Georg-August-Universität Göttingen": "University of Göttingen",
    "Eidgenössische Technische Hochschule Zürich": "ETH Zurich",
    "Universiteit Leiden": "Leiden University",
    "Technische Universität München": "Technical University of Munich",
    "Københavns Universitet": "University of Copenhagen",
    "Uppsala universitet": "Uppsala University",
}


def timing(records, laureates):
    """Share of joint work dated up to the year of the first award. One row per laureate and joint work."""
    joint = records[records.screened & (records.groupby(["openalex_work_id", "screened"]).laureate_id.transform("nunique") > 1)]
    after = joint.publication_year > joint.laureate_id.map(laureates.award_year)
    table = after.groupby(joint.laureate_id.map(laureates.field)).agg(entries="size", after_award="sum").reindex(FIELDS)
    table.loc["All fields"] = table.sum()
    table["percent_up_to_award"] = (100 * (1 - table.after_award / table.entries)).round(1)
    return table.rename_axis("field").reset_index()[["field", "entries", "percent_up_to_award"]]


def coauthored_by_age(records, laureates):
    """Screened works with at least two authors, published at ages 15 to 99 and not after death."""
    table = records[records.screened].copy()
    for column in ("birth_year", "death_year", "award_year"):
        table[column] = table.laureate_id.map(laureates[column])
    table = table.dropna(subset=["publication_year", "birth_year", "award_year", "authors_on_work"])
    table = table[table.death_year.isna() | (table.publication_year <= table.death_year)]
    table["with_laureate"] = table.groupby("openalex_work_id").laureate_id.transform("nunique") > 1
    table["age"] = table.publication_year - table.birth_year
    table = table[table.age.between(15, 99)]
    table["age_from"] = (table.age // 5 * 5).astype(int)
    table["coauthored"] = table.authors_on_work > 1
    table["with_laureate"] &= table.coauthored
    return table


def age_profile(table):
    """Mean number of coauthored works per active laureate and five-year age band."""
    per_laureate = table.groupby(["age_from", "laureate_id"])[["coauthored", "with_laureate"]].sum()
    result = per_laureate.groupby("age_from").agg(
        active_laureates=("coauthored", "size"),
        mean_coauthored=("coauthored", "mean"),
        mean_with_laureate=("with_laureate", "mean"),
    )
    return result.round(2).reset_index()


def age_by_award_status(table):
    works = table[table.coauthored]
    status = np.where(works.publication_year <= works.award_year, "up to award", "after award")
    return (
        works.groupby(["age_from", status])
        .agg(
            laureates=("laureate_id", "nunique"),
            coauthored_works=("coauthored", "size"),
            works_with_laureate=("with_laureate", "sum"),
        )
        .rename_axis(["age_from", "period"])
        .reset_index()
    )


def name_key(name):
    plain = unicodedata.normalize("NFKD", str(name)).encode("ascii", "ignore").decode().lower()
    return re.sub(r"^the |,? in the city of new york", "", plain).strip()


def education(laureates):
    """Laureates per institution of study. An institution counts once per laureate, however many degrees."""
    degrees = (
        read_table("laureate")
        .melt("nobel_laureate_id", ["bachelor", "master", "doctoral"], value_name="written_name")
        .dropna(subset=["written_name"])
    )
    institutions = read_table("institution")
    institutions["key"] = institutions.institution_display_name.map(name_key)
    names = (
        institutions.assign(school=institutions.type.eq("education"))
        .sort_values("school", ascending=False, kind="stable")
        .drop_duplicates("key")
        .set_index("key")
        .institution_display_name
    )
    degrees["institution"] = degrees.written_name.replace(ENGLISH_NAMES).map(name_key).map(names)
    links = degrees.dropna(subset=["institution"]).drop_duplicates(["nobel_laureate_id", "institution"])
    print(
        f"degree entries matched: {degrees.institution.notna().mean():.1%} | laureates: {links.nobel_laureate_id.nunique()} "
        f"| institutions: {links.institution.nunique()}"
    )
    counts = pd.crosstab(links.institution, links.nobel_laureate_id.map(laureates.field)).reindex(columns=FIELDS, fill_value=0)
    order = counts.sum(axis=1).sort_values(ascending=False, kind="stable").index
    return counts.loc[order].head(25).reset_index()


def migration(laureates):
    """Country of birth against country at the first award."""
    places = read_table("laureate_location_info")
    birth = places[places.location_type == "birth"].set_index("nobel_laureate_id")
    award = (
        places[places.location_type == "award"]
        .sort_values("date")
        .drop_duplicates("nobel_laureate_id")
        .set_index("nobel_laureate_id")
    )
    columns = ["country", "continent"]
    moves = birth[columns].join(award[columns], lsuffix="_birth", rsuffix="_award", how="inner")
    moves = moves.replace({"country_birth": HISTORICAL_NAMES, "country_award": HISTORICAL_NAMES})
    moves["country_changed"] = moves.country_birth != moves.country_award
    moves["continent_changed"] = moves.continent_birth != moves.continent_award
    print(f"laureates with both countries: {len(moves)} | moved: {moves.country_changed.sum()}")
    routes = (
        moves[moves.country_changed]
        .groupby(["country_birth", "country_award"])
        .size()
        .rename("laureates")
        .reset_index()
        .sort_values(["laureates", "country_birth", "country_award"], ascending=[False, True, True])
    )
    decade = moves.index.map(laureates.award_year) // 10 * 10
    by_decade = moves.groupby(decade)[["country_changed", "continent_changed"]].mean().round(2)
    return routes, by_decade.rename_axis("decade").reset_index()


def earlier_pairs(pairs, laureates):
    """Pairs with a joint work dated before the year in which both had received a prize (Sec. 7.3)."""
    award = laureates.award_year
    both = np.maximum(pairs.laureate_id_1.map(award), pairs.laureate_id_2.map(award))
    early = pairs[pairs.publication_year < both]
    print(
        f"pairs with joint work before both prizes: {len(early[PAIR].drop_duplicates())} of {len(pairs[PAIR].drop_duplicates())}"
    )


def main():
    laureates, records = load_laureates(), load_derived("records")
    ages = coauthored_by_age(records, laureates)
    routes, by_decade = migration(laureates)
    tables = {
        "timing_by_field": timing(records, laureates),
        "age_profile": age_profile(ages),
        "age_by_award_status": age_by_award_status(ages),
        "education_top25": education(laureates),
        "migration_routes": routes,
        "migration_by_decade": by_decade,
    }
    for name, table in tables.items():
        table.to_csv(DATA / f"{name}.csv", index=False)
    earlier_pairs(load_derived("pair_works"), laureates)


if __name__ == "__main__":
    main()
