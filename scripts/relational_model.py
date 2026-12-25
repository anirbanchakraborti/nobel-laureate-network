"""Joint works per person-year before and after the award, and the profile of the population (Table 4).
Reads data/laureates.csv, data/laureate_measures.csv; writes data/relational_results.json."""

import json, numpy as np, pandas as pd

L = pd.read_csv("data/laureates.csv").sort_values("id").reset_index(drop=True)
O = {}
# person-years before and after the first award (from age 25; to death or 2024)
P = {}
for nm, (m, q) in dict(
    Physics=(5290, 0.781),
    Chemistry=(1885, 0.673),
    **{"Physiology or Medicine": (3225, 0.669), "Economic Sciences": (2413, 0.803)}
).items():
    g = L[L.field == nm]
    pre = (g.award_year - g.birth_year - 25 + 1).clip(lower=0).sum()
    end = np.minimum(g.death_year.fillna(2024), 2024)
    post = (end - g.award_year).clip(lower=0).sum()
    e2 = np.where(g.death_year.isna() & (2024 - g.birth_year >= 85) & (g.award_year <= 2016), 2016, end)
    post2 = np.clip(e2 - g.award_year, 0, None).sum()
    P[nm] = [m * q, m * (1 - q), float(pre), float(post), float(post2)]
P["All fields"] = [12813 * 0.741, 12813 * 0.259] + [sum(P[k][c] for k in list(P)) for c in (2, 3, 4)]
O["person_years"] = {
    k: dict(
        pre_py=v[2],
        post_py=v[3],
        post_py_low=v[4],
        pre_rate=100 * v[0] / v[2],
        post_rate=100 * v[1] / v[3],
        post_rate_hi=100 * v[1] / v[4],
    )
    for k, v in P.items()
}
json.dump(O, open("data/relational_results.json", "w"), indent=1)
print(json.dumps(O["person_years"], indent=0))
# collective profile
M = pd.read_csv("data/laureate_measures.csv").set_index("id")
L["k"] = L.id.map(M.partners).fillna(0)
L["age"] = L.award_year - L.birth_year


def prof(g):
    return dict(
        n=len(g),
        women=int((g.gender == "Female").sum()),
        age=float(g.age.mean()),
        isolated=float(100 * (g.k == 0).mean()),
        partners=float(g.k.mean()),
    )


PR = {f: prof(g) for f, g in L.groupby("field")}
PR.update(
    {
        str(b): prof(L[(L.award_year > a) & (L.award_year <= b)])
        for a, b in ((1900, 1920), (1920, 1940), (1940, 1960), (1960, 1980), (1980, 2000), (2000, 2025))
    }
)
PR["all"] = prof(L)
PR["women"] = prof(L[L.gender == "Female"])
ns = L[L.field != "Economic Sciences"]
PR["natural sciences since 2001"] = prof(ns[ns.award_year > 2000])
O["profile"] = PR
P1 = L[L.award_year <= 2016]
inst = P1.award_institution.dropna().str.split("|").explode()
inst = inst[inst != ""]
vc = inst.value_counts()
O["institutions"] = dict(
    n=len(vc),
    top=vc.head(12).to_dict(),
    share10=float(inst[inst.isin(vc.head(10).index)].index.nunique() / inst.index.nunique()),
    base=int(inst.index.nunique()),
)
json.dump(O, open("data/relational_results.json", "w"), indent=1)
if __name__ == "__main__":
    print(json.dumps(PR, indent=0))
    print(O["institutions"])
