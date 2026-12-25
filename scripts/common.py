"""Shared paths, constants and loaders.

Raw data: the Figshare dataset (https://doi.org/10.6084/m9.figshare.26963326), about 3.5 GB unpacked.
Give its location with the environment variable NOBEL_DATASET, or unpack it to raw/. The folder must
contain the subfolders db_data/ and json/. Scripts that do not need the raw data work without it.
"""

import os
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA = Path(os.environ.get("NOBEL_DATA", ROOT / "data"))  # small result tables, part of the repository
DERIVED = Path(os.environ.get("NOBEL_DERIVED", ROOT / "derived"))  # large intermediate files, not in the repository

FIELDS = ["Physics", "Chemistry", "Physiology or Medicine", "Economic Sciences"]
COLORS = dict(zip(FIELDS, ["#1a6df5", "#f0282d", "#08b047", "#0b0712"]))
CROSS_COLOR = "#b800b8"  # ties between two fields
PAIR = ["laureate_id_1", "laureate_id_2"]

# Records counted as joint research
ALLOWED_TYPES = ["article", "book-chapter", "preprint", "review"]
# Nine works removed by hand: letters signed by many laureates, books about laureates, a supplier catalog
EXCLUDED_WORKS = [
    "W2187123491",
    "W162504986",
    "W2460037012",
    "W2746657635",
    "W2102792634",
    "W4253406767",
    "W4250833157",
    "W1781496595",
    "W2011524205",
]
MIN_AGE = 15  # a work dated before this age, or after death, has a doubtful date


def dataset_dir():
    """Folder of the raw dataset (the one that holds db_data/ and json/)."""
    start = Path(os.environ.get("NOBEL_DATASET", ROOT / "raw"))
    for folder in [start, *(p.parent for p in start.rglob("db_data"))]:
        if (folder / "db_data").is_dir() and (folder / "json").is_dir():
            return folder
    raise FileNotFoundError(f"No dataset with db_data/ and json/ found in {start}. See scripts/common.py.")


def read_table(name, **options):
    return pd.read_csv(dataset_dir() / "db_data" / f"{name}.csv", **options)


def read_large_table(name, columns, keep):
    """Read a large table in parts and keep the rows selected by the function `keep`."""
    return pd.concat(part[keep(part)] for part in read_table(name, usecols=columns, chunksize=500_000))


def load_laureates():
    """One row per laureate: name, gender, years of birth, death and first award, field of the first award."""
    people = read_table("laureate").set_index("nobel_laureate_id")
    awards = read_table("award_info").merge(read_table("nobel_prize_category"), left_on="category_id", right_on="id")
    first = awards.sort_values("award_year").drop_duplicates("nobel_laureate_id").set_index("nobel_laureate_id")

    def year(column):  # incomplete dates such as 1898-00-00 cannot be read and stay empty
        return pd.to_datetime(people[column], errors="coerce", format="mixed").dt.year

    table = pd.DataFrame(
        {
            "name": people.known_name,
            "gender": people.gender,
            "field": first.category,
            "award_year": first.award_year,
            "birth_year": year("birth_date"),
            "death_year": year("death_date"),
        }
    )
    return table.rename_axis("laureate_id")


def load_derived(name):
    path = DERIVED / f"{name}.parquet"
    if not path.exists():
        raise FileNotFoundError(f"{path} is missing. Run scripts/prepare_data.py first (needs the raw dataset).")
    return pd.read_parquet(path)
