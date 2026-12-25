# Collaboration Patterns and Scientific Prosopography of Nobel Laureates

Code and data for the paper by Parth Sharma, Anuradha Rajput, Rajesh Dey, Hirdesh K. Pharasi and Anirban Chakraborti (`paper/main.pdf`).

The project maps joint publications among the 757 Nobel laureates in Physics, Chemistry, Physiology or Medicine, and Economic Sciences (1901–2025).

## Quick start

Tested with Python 3.13. Run all commands from the main folder.

```bash
pip install -r requirements.txt
python scripts/make_figures.py            # all figures, from the results included here
python scripts/make_figures.py brokers    # one figure
```

## Folders

| Folder | Content |
|---|---|
| `scripts/` | all code |
| `data/` | list of ties, laureate table and results |
| `figs/` | figures as PDF |
| `tests/` | test of the raw-data scripts on a small invented dataset |
| `source_images/` | drawing used for Fig. 1 when the raw dataset is not at hand |
| `paper/` | LaTeX source and PDF of the paper |

## Reproduce everything

| Step | Command (`python scripts/...`) | Purpose | In the paper | Time |
|---|---|---|---|---|
| 1 * | `prepare_data.py` | reads and screens 245,523 works, finds joint works and doubtful dates, writes the list of ties | Sec. 2 | several minutes |
| 2 * | `describe_laureates.py` | timing and age of publication, places of study, migration | Figs. 10, 11 | minutes |
| 3 | `network_analysis.py` | network structure, random ensembles, removal of ties, betweenness ranks, isolation | Figs. 2–4, 7–9; Tables 1, 2 | about 25 min |
| 4 | `distribution_tests.py` | power law and alternative distributions, 10,000 simulations per model | Figs. 5, 6; Table 3 | about 10 min |
| 5 | `relational_model.py`, then `tie_tests.py` | profile of the laureates; tests of weak ties and of shared characteristics against chance | Fig. 7; Table 4; Sec. 7.4 | seconds |
| 6 | `make_figures.py` | draws the figures, including some that are not in the paper | all | 1 min |
| 7 * | `draw_coauthor_network.py` | network of laureates and their 265,749 other coauthors | Fig. 1 | minutes |

\* needs the raw dataset. Steps 3 to 6 work without it, from the files in `data/`.

Optional: `build_laureates.py` rebuilds `data/laureates.csv` (needs internet), `check_pairs.py`\* examines the strongest pairs, large teams, duplicate titles and doubtful dates, `check_powerlaw.py` repeats the power-law fit with the `powerlaw` package, `check_growth_process.py` compares the joint works per pair with a process of preferential repetition (Sec. 5.2), and `extra_analyses.py` prints supporting results that are not in the paper.

For a quick trial: `NREP=20 python scripts/network_analysis.py` and `NSIM=100 python scripts/distribution_tests.py`. This replaces the included results with rougher ones; `git checkout data` restores them.

To compile the paper: `cd paper && pdflatex main` (three times).

## Raw dataset

Download the dataset of Jiang et al. from https://doi.org/10.6084/m9.figshare.26963326 (about 3.5 GB) and unpack it to `raw/`, or set `NOBEL_DATASET` to its folder. It must contain `db_data/` (CSV files) and `json/` (with `publication_records.json`). Intermediate files go to `derived/`. Neither folder is part of the repository.

`prepare_data.py` compares its counts with those of the paper and writes nothing if they differ. The screening rules and the nine works removed by hand are in `scripts/common.py`.

## Power-law fit

`distribution_tests.py` follows Clauset, Shalizi and Newman (2009): discrete maximum likelihood, choice of the cutoff by the Kolmogorov–Smirnov distance, goodness of fit by simulation with parameters re-estimated in every sample, and likelihood-ratio comparison with exponential, lognormal and truncated forms. Result for joint works per pair: exponent 1.91 (95% interval 1.87–1.97), cutoff 1, D = 0.006, p = 0.93.

## Data

**`data/nobel_edges.csv`**: 1,288 pairs of laureates

| Column | Meaning |
|---|---|
| `laureate_id_1`, `laureate_id_2` | nobelprize.org laureate numbers |
| `shared_works` | joint works after screening |
| `works_without_doubtful_dates` | the same without works dated before age 15 or after death; 0 means the pair is not in the main network |
| `name_1`, `field_1`, `name_2`, `field_2` | name and field of first award |

**`data/laureates.csv`**: 757 laureates

| Column | Meaning |
|---|---|
| `id` | laureate number; negative for 11 laureates honored from 2017 who have no tie |
| `name`, `field`, `gender`, `award_year` | first award |
| `birth_year`, `death_year` | deaths are complete only to 2016 |
| `birth_country`, `award_country`, `award_institution` | present-day states; empty for laureates honored from 2017 |
| `source` | public list or entered by hand |

Other files:

| File | Content |
|---|---|
| `laureate_measures.csv` | network measures of the 588 connected laureates |
| `*_results.json`, `tie_tests.json`, `network_arrays.npz`, `degree_counts.json`, `pair_weights.json`, `strength.json` | output of steps 3 to 5 |
| `timing_by_field.csv`, `age_profile.csv`, `age_by_award_status.csv`, `education_top25.csv`, `migration_routes.csv`, `migration_by_decade.csv` | output of step 2 |
| `country_points.csv` | approximate positions of countries for the map, set by hand |
| `land/` | outlines of the continents (Natural Earth, public domain) |

## Sources

- Jiang et al., *A comprehensive dataset for Nobel laureates in the scientific and economic categories*, https://doi.org/10.6084/m9.figshare.26963326
- TidyTuesday, Nobel laureate winners, 14 May 2019, https://github.com/rfordatascience/tidytuesday
- Natural Earth, https://www.naturalearthdata.com

## License

The MIT License (`LICENSE`, copyright Anirban Chakraborti) covers the code only, that is, the files in `scripts/` and `tests/`. It does not cover the paper and figures (`paper/`, `figs/`, `source_images/`), which remain with the authors, or the data (`data/`), which are derived from the sources above and follow their terms.
