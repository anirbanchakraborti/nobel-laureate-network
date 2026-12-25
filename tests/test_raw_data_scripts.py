"""Tests the scripts that read the raw dataset on a small invented dataset with the same layout.

Run from the main folder: python tests/test_raw_data_scripts.py   (takes some seconds, changes nothing in data/)
"""

import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
WORK = "https://openalex.org/W"
AUTHOR = "https://openalex.org/A"


def write_dataset(folder):
    """Six laureates. Laureate 6 has no profile. Work 7 has an excluded type, work 8 is on the list of excluded works."""
    (folder / "db_data").mkdir(parents=True)
    (folder / "json").mkdir()

    def table(name, columns, rows):
        pd.DataFrame(rows, columns=columns).to_csv(folder / "db_data" / f"{name}.csv", index=False)

    table(
        "nobel_prize_category",
        ["id", "category"],
        [(1, "Economic Sciences"), (2, "Physics"), (3, "Chemistry"), (4, "Physiology or Medicine")],
    )
    table(
        "laureate",
        ["nobel_laureate_id", "known_name", "gender", "birth_date", "death_date", "bachelor", "master", "doctoral"],
        [
            (1, "A One", "male", "1900-01-01", "1960-01-01", "Uppsala universitet", None, "Uppsala universitet"),
            (2, "B Two", "female", "1910-05-05", None, "Uppsala University", None, None),
            (3, "C Three", "male", "1920-01-01", None, None, None, "Nowhere College"),
            (4, "D Four", "male", "1930-01-01", None, None, None, None),
            (5, "E Five", "male", "1940-00-00", None, None, None, None),
            (6, "F Six", "male", "1870-01-01", "1930-01-01", None, None, None),
        ],
    )
    table(
        "award_info",
        ["nobel_laureate_id", "award_year", "category_id"],
        [(1, 1950, 2), (2, 1950, 2), (3, 1970, 3), (4, 1980, 4), (5, 1990, 1), (6, 1912, 3), (1, 1956, 3)],
    )
    table("laureate_openalex_matching", ["openalex_author_id", "nobel_laureate_id"], [(f"{AUTHOR}{i}", i) for i in range(1, 6)])
    table(
        "laureate_location_info",
        ["nobel_laureate_id", "location_type", "date", "country", "continent"],
        [
            (1, "birth", "1900", "Prussia", "Europe"),
            (1, "award", "1950", "Germany", "Europe"),
            (1, "award", "1956", "USA", "North America"),
            (2, "birth", "1910", "Sweden", "Europe"),
            (2, "award", "1950", "USA", "North America"),
        ],
    )
    table(
        "institution",
        ["openalex_institution_id", "institution_display_name", "type"],
        [("I1", "Uppsala University", "education")],
    )

    # work: (year, type, laureates, other authors)
    works = {
        "1": (1940, "article", [1, 2], [101]),
        "2": (1955, "article", [1, 2], []),
        "3": (1965, "article", [1, 3], []),
        "4": (1970, "review", [3], [101, 102]),
        "5": (1985, "article", [3, 4], list(range(200, 211))),
        "6": (1980, "article", [2], []),
        "7": (1950, "letter", [2, 3], []),
        "2187123491": (1990, "article", [4, 5], []),
    }
    with open(folder / "json" / "publication_records.json", "w") as file:
        for work, (year, kind, laureates, _) in works.items():
            for laureate in laureates:
                file.write(
                    json.dumps(
                        {"laureate_id": str(laureate), "openalex_work_id": WORK + work, "publication_year": year, "type": kind}
                    )
                    + "\n"
                )
    rows = [(WORK + w, AUTHOR + str(a), "I1") for w, (_, _, laureates, others) in works.items() for a in laureates + others]
    table(
        "work_authorship", ["openalex_work_id", "openalex_author_id", "openalex_institution_id"], rows + rows[:3]
    )  # with repeats
    table("work", ["openalex_work_id", "title"], [(WORK + w, "Same title" if w in "12" else f"Title {w}") for w in works])


def main():
    with tempfile.TemporaryDirectory() as temporary:
        copy = Path(temporary) / "repository"
        for part in ("scripts", "data"):
            shutil.copytree(ROOT / part, copy / part, ignore=shutil.ignore_patterns("__pycache__"))
        write_dataset(copy / "raw" / "nobel")

        def run(script, *options, expect=0):
            result = subprocess.run(
                [sys.executable, f"scripts/{script}", *options],
                cwd=copy,
                capture_output=True,
                text=True,
                env={**os.environ, "NOBEL_DATASET": str(copy / "raw")},
            )
            assert result.returncode == expect, f"{script}\n{result.stdout}\n{result.stderr}"
            return result.stdout

        before = (copy / "data" / "nobel_edges.csv").read_text()
        run("prepare_data.py", expect=1)  # wrong counts must not overwrite the list of ties
        assert (copy / "data" / "nobel_edges.csv").read_text() == before
        run("prepare_data.py", "--skip-checks")

        edges = pd.read_csv(copy / "data" / "nobel_edges.csv").set_index(["laureate_id_1", "laureate_id_2"])
        assert edges.shared_works.to_dict() == {(1, 2): 2, (1, 3): 1, (3, 4): 1}
        assert edges.works_without_doubtful_dates.to_dict() == {(1, 2): 2, (1, 3): 0, (3, 4): 1}  # 1965 is after a death
        records = pd.read_parquet(copy / "derived" / "records.parquet").set_index(["laureate_id", "openalex_work_id"])
        assert records.authors_on_work[1, WORK + "1"] == 3 and records.authors_on_work[4, WORK + "5"] == 13
        assert len(pd.read_parquet(copy / "derived" / "coauthor_ties.parquet")) == 2 + 1 + 1 + 22

        assert "before both prizes: 2 of 3" in run("describe_laureates.py")  # 1-2 (1940) and 1-3 (1965)
        read = lambda name: pd.read_csv(copy / "data" / f"{name}.csv")
        timing = read("timing_by_field").set_index("field")
        assert timing.entries["All fields"] == 8 and timing.entries["Physics"] == 5
        assert timing.percent_up_to_award["Physics"] == 40.0
        education = read("education_top25")
        assert education.values.tolist() == [["Uppsala University", 2, 0, 0, 0]]
        assert read("migration_routes").values.tolist() == [["Sweden", "USA", 1]]  # Prussia to Germany is no migration
        ages = read("age_profile").set_index("age_from")
        assert ages.active_laureates[65] == 1 and ages.mean_with_laureate[65] == 1  # laureate 3 in 1985

        assert "Records with doubtful dates: 1 of 4" in run("check_pairs.py")
        run("draw_coauthor_network.py")
        assert (copy / "figs" / "fig_ego_network.pdf").stat().st_size > 5_000
        assert "6. Other definitions of a tie" in run("extra_analyses.py")
    print("All tests passed.")


if __name__ == "__main__":
    main()
