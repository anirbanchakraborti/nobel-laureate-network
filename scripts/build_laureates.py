"""Builds data/laureates.csv: award years, life dates, gender, countries and institutions of the 757 laureates.
Laureates up to 2016 come from the public TidyTuesday list; those of 2017-2025 are entered below by hand.
The checks printed at the end compare the table with the totals of the main dataset. Needs an internet connection."""

RAW = "https://raw.githubusercontent.com/rfordatascience/tidytuesday/master/data/2019/2019-05-14/nobel_winners.csv"
import pandas as pd, re, numpy as np

N = pd.read_csv(RAW)
N = N[N.category.isin(["Physics", "Chemistry", "Medicine", "Economics"]) & (N.laureate_type == "Individual")]
FM = {"Physics": "Physics", "Chemistry": "Chemistry", "Medicine": "Physiology or Medicine", "Economics": "Economic Sciences"}
cur = lambda s: None if pd.isna(s) else (re.search(r"\((.+)\)", s).group(1) if "(" in s else s)
rows = []
for i, g in N.sort_values("prize_year").groupby("laureate_id"):
    a = g.iloc[0]
    h = g[(g.prize_year == a.prize_year) & (g.category == a.category)]
    rows.append(
        dict(
            id=i,
            name=a.full_name,
            field=FM[a.category],
            award_year=a.prize_year,
            birth_year=str(a.birth_date)[:4],
            death_year=str(a.death_date)[:4],
            birth_country=cur(a.birth_country),
            award_institution="|".join(
                sorted({f"{o} ({c})" for o, c in zip(h.organization_name, h.organization_city) if isinstance(o, str)})
            ),
            award_country=cur(a.organization_country),
            source="open list",
        )
    )
S = """2017 M Jeffrey C. Hall 1945;Michael Rosbash 1944;Michael W. Young 1949
2017 P Rainer Weiss 1932 2025;Barry C. Barish 1936;Kip S. Thorne 1940
2017 C Jacques Dubochet 1942;Joachim Frank 1940;Richard Henderson 1945
2017 E Richard H. Thaler 1945
2018 M James P. Allison 1948;Tasuku Honjo 1942
2018 P Arthur Ashkin 1922 2020;Gérard Mourou 1944;Donna Strickland 1959
2018 C Frances H. Arnold 1956;George P. Smith 1941;Sir Gregory P. Winter 1951
2018 E William D. Nordhaus 1941;Paul M. Romer 1955
2019 M William G. Kaelin Jr 1957;Sir Peter J. Ratcliffe 1954;Gregg L. Semenza 1956
2019 P James Peebles 1935;Michel Mayor 1942;Didier Queloz 1966
2019 C John B. Goodenough 1922 2023;M. Stanley Whittingham 1941;Akira Yoshino 1948
2019 E Abhijit Banerjee 1961;Esther Duflo 1972;Michael Kremer 1964
2020 M Harvey J. Alter 1935;Michael Houghton 1949;Charles M. Rice 1952
2020 P Roger Penrose 1931;Reinhard Genzel 1952;Andrea Ghez 1965
2020 C Emmanuelle Charpentier 1968;Jennifer A. Doudna 1964
2020 E Paul R. Milgrom 1948;Robert B. Wilson 1937
2021 M David Julius 1955;Ardem Patapoutian 1967
2021 P Syukuro Manabe 1931;Klaus Hasselmann 1931;Giorgio Parisi 1948
2021 C Benjamin List 1968;David W.C. MacMillan 1968
2021 E David Card 1956;Joshua D. Angrist 1960;Guido W. Imbens 1963
2022 M Svante Pääbo 1955
2022 P Alain Aspect 1947;John F. Clauser 1942;Anton Zeilinger 1945
2022 C Carolyn Bertozzi 1966;Morten Meldal 1954
2022 E Ben Bernanke 1953;Douglas Diamond 1953;Philip Dybvig 1955
2023 M Katalin Karikó 1955;Drew Weissman 1959
2023 P Pierre Agostini 1941;Ferenc Krausz 1962;Anne L’Huillier 1958
2023 C Moungi Bawendi 1961;Louis Brus 1943;Aleksey Yekimov 1945
2023 E Claudia Goldin 1946
2024 M Victor Ambros 1953;Gary Ruvkun 1952
2024 P John J. Hopfield 1933;Geoffrey Hinton 1947
2024 C David Baker 1962;Demis Hassabis 1976;John Jumper 1985
2024 E Daron Acemoglu 1967;Simon Johnson 1963;James A. Robinson 1960
2025 M Mary E. Brunkow 1961;Fred Ramsdell 1960;Shimon Sakaguchi 1951
2025 P John Clarke 1942;Michel H. Devoret 1953;John M. Martinis 1958
2025 C Susumu Kitagawa 1951;Richard Robson 1937;Omar M. Yaghi 1965
2025 E Joel Mokyr 1946;Philippe Aghion 1956;Peter Howitt 1946"""
D = pd.read_csv("data/nobel_edges.csv")
lab = {**dict(zip(D.name_1, zip(D.laureate_id_1, D.field_1))), **dict(zip(D.name_2, zip(D.laureate_id_2, D.field_2)))}
K = dict(M=2, P=0, C=1, E=3)
F = list(FM.values())
neg = -1
used = set()
for l in S.split("\n"):
    y, c, r = l.split(" ", 2)
    for p in r.split(";"):
        m = re.match(r"(.+?) (\d{4})(?: (\d{4}))?$", p)
        nm = m[1]
        f = F[K[c]]
        if nm in lab:
            i, ff = lab[nm]
            assert ff == f, (nm, ff)
            used.add(i)
        else:
            i = neg
            neg -= 1
            print("not in pair list:", nm)
        rows.append(
            dict(
                id=i,
                name=nm,
                field=f,
                award_year=int(y),
                birth_year=m[2],
                death_year=m[3] or "nan",
                birth_country=None,
                award_institution="",
                award_country=None,
                source="added 2017-2025",
            )
        )
L = pd.DataFrame(rows)
L["birth_year"] = pd.to_numeric(L.birth_year, errors="coerce")
L["death_year"] = pd.to_numeric(L.death_year, errors="coerce")
L.loc[L.id == 745, "birth_year"] = 1943
L.loc[L.id == 841, "birth_year"] = 1952
L.loc[L.id == 864, "birth_year"] = 1959
assert len(L) == 757 and L.id.is_unique
ids = set(D.laureate_id_1) | set(D.laureate_id_2)
fd = {v[0]: v[1] for v in lab.values()}
print(
    "missing",
    ids - set(L.id),
    "field mismatch",
    [(i, fd[i], L.set_index("id").field[i]) for i in ids if fd[i] != L.set_index("id").field[i]],
)
dec = L.award_year // 10 * 10
print(L.field.value_counts().to_dict())
print(dec.value_counts().sort_index().tolist(), "paper [33,23,33,38,30,54,59,79,75,77,99,97,60]")
iso = L[~L.id.isin(ids)]
print(len(iso))
print(pd.crosstab(iso.field, iso.award_year // 10 * 10))
print("mean age at award", (L.award_year - L.birth_year).mean())
b = L.dropna(subset=["birth_country", "award_country"])
print("movers <=2016", (b.birth_country != b.award_country).sum(), len(b))
H = {
    "Federal Republic of Germany": "Germany",
    "West Germany": "Germany",
    "East Germany": "Germany",
    "Union of Soviet Socialist Republics": "Russia",
    "USSR": "Russia",
    "Scotland": "United Kingdom",
    "Northern Ireland": "United Kingdom",
    "Prussia": "Germany",
    "Czechoslovakia": "Czech Republic",
}
L["award_country"] = L.award_country.replace(H)
L["birth_country"] = L.birth_country.replace(H)
G = pd.read_csv(RAW).drop_duplicates("laureate_id").set_index("laureate_id").gender
W = {
    "Donna Strickland",
    "Frances H. Arnold",
    "Esther Duflo",
    "Andrea Ghez",
    "Emmanuelle Charpentier",
    "Jennifer A. Doudna",
    "Carolyn Bertozzi",
    "Katalin Karikó",
    "Anne L’Huillier",
    "Claudia Goldin",
    "Mary E. Brunkow",
}
g = L.id.map(G)
L.insert(3, "gender", np.where(g.notna(), g, np.where(L.name.isin(W), "Female", "Male")))
print(L.award_country.value_counts().to_dict())
print(L.birth_country.value_counts().to_dict())
L.to_csv("data/laureates.csv", index=False)
e = D.merge(L[["id", "award_year", "birth_year", "death_year"]], left_on="laureate_id_1", right_on="id").merge(
    L[["id", "award_year", "birth_year", "death_year"]], left_on="laureate_id_2", right_on="id", suffixes=("a", "b")
)
print("co-recipient pairs", ((e.award_yeara == e.award_yearb) & (e.field_1 == e.field_2)).sum(), "paper 210")
e["ref"] = e[["award_yeara", "award_yearb"]].max(axis=1)
print("ref year>=2024", (e.ref >= 2024).sum())
e["ov"] = e[["death_yeara", "death_yearb"]].fillna(2025).min(axis=1) - e[["birth_yeara", "birth_yearb"]].max(axis=1)
print("overlap<20 yrs", (e.ov < 20).sum(), "of which still in clean", ((e.ov < 20) & (e.works_without_doubtful_dates > 0)).sum())
print(
    e[(e.ov < 20) & (e.works_without_doubtful_dates > 0)][
        ["name_1", "name_2", "shared_works", "works_without_doubtful_dates", "ov"]
    ]
)
