"""Network results of the paper.
Main network: pairs with at least one shared work that has no doubtful date (1,221 ties).
Reads data/nobel_edges.csv and data/laureates.csv; writes data/network_results.json, data/laureate_measures.csv, data/network_arrays.npz.
"""

import json, os, random, numpy as np, pandas as pd, igraph as ig
from scipy import stats
from numba import njit

SEED = 20261225
rng = np.random.default_rng(SEED)
random.seed(SEED)
ig.set_random_number_generator(random)
F = ["Physics", "Chemistry", "Physiology or Medicine", "Economic Sciences"]
NREP = int(os.environ.get("NREP", 1000))
L = pd.read_csv("data/laureates.csv").sort_values("id").reset_index(drop=True)
D = pd.read_csv("data/nobel_edges.csv")
ix = {v: i for i, v in enumerate(L.id)}
N = len(L)
# names as in the pair list
nm = {**dict(zip(D.laureate_id_1, D.name_1)), **dict(zip(D.laureate_id_2, D.name_2))}
name = np.array([nm.get(i, n) for i, n in zip(L.id, L.name)])
fld = np.array([F.index(f) for f in L.field])
yr = L.award_year.values
by = L.birth_year.values
dy = L.death_year.fillna(2025).values
dec = yr // 10 * 10
EA = np.array([(ix[a], ix[b]) for a, b in zip(D.laureate_id_1, D.laureate_id_2)])
wa = D.shared_works.values
wc = D.works_without_doubtful_dates.values
keep = wc > 0
E = EA[keep]
w = wc[keep]
O = {}


def G(e):
    return ig.Graph(n=N, edges=[tuple(map(int, x)) for x in e])


def giant(g):
    m = np.array(g.connected_components().membership)
    return np.where(m == np.bincount(m).argmax())[0]


def bet(g, gc=None):
    gc = giant(g) if gc is None else gc
    n = len(gc)
    b = np.zeros(N)
    b[gc] = np.array(g.induced_subgraph(gc).betweenness()) / ((n - 1) * (n - 2) / 2) * 100
    return b


def fassort(e):
    M = np.zeros((4, 4))
    np.add.at(M, (fld[e[:, 0]], fld[e[:, 1]]), 1)
    M = (M + M.T) / M.sum() / 2
    q = M.sum(0)
    return float((np.trace(M) - (q**2).sum()) / (1 - (q**2).sum()))


def dassort(e, g=None):
    k = np.bincount(e.ravel(), minlength=N)
    x, y = k[e[:, 0]], k[e[:, 1]]
    return float(np.corrcoef(np.r_[x, y], np.r_[y, x])[0, 1])


def summ(e, ww):
    g = G(e)
    k = np.array(g.degree())
    s = g.connected_components().sizes()
    gc = giant(g)
    h = g.induced_subgraph(gc)
    c = np.array(g.transitivity_local_undirected(mode="nan"))
    b = bet(g, gc)
    o = np.argsort(-b)[:12]
    cr = fld[e[:, 0]] != fld[e[:, 1]]
    co = np.array(g.coreness())
    return dict(
        ties=len(e),
        weight=int(ww.sum()),
        connected=int((k > 0).sum()),
        isolated=int((k == 0).sum()),
        components=int(sum(x > 1 for x in s)),
        giant=len(gc),
        giant_fields=np.bincount(fld[gc], minlength=4).tolist(),
        second=sorted(s)[-2],
        second_fields=(
            np.bincount(
                fld[[i for i, x in enumerate(g.connected_components().membership) if s[x] == sorted(s)[-2]]], minlength=4
            ).tolist()
            if sorted(s)[-2] > 2
            else None
        ),
        clustering=float(np.nanmean(c)),
        n_k2=int((k > 1).sum()),
        distance=h.average_path_length(),
        diameter=h.diameter(),
        deg_assort=dassort(e),
        field_r=fassort(e),
        cross=float(cr.mean()),
        n_cross=int(cr.sum()),
        core=int(co.max()),
        core_n=int((co == co.max()).sum()),
        core_fields=np.bincount(fld[co == co.max()], minlength=4).tolist(),
        mean_k=float(k[k > 0].mean()),
        top=[(name[i], round(float(b[i]), 2), int(k[i])) for i in o],
    )


gap = abs(yr[E[:, 0]] - yr[E[:, 1]])
V = {"all": (EA, wa), "main": (E, w), "repeat": (E[w > 1], w[w > 1]), "near20": (E[gap <= 20], w[gap <= 20])}
O["versions"] = {k: summ(*v) for k, v in V.items()}
g = G(E)
k = np.array(g.degree())
s = np.zeros(N)
np.add.at(s, E[:, 0], w)
np.add.at(s, E[:, 1], w)
GC = giant(g)
B = bet(g, GC)
# ---- measures per laureate
sub = g.induced_subgraph(GC)
cl = np.full(N, np.nan)
cl[GC] = sub.closeness()
ev = np.full(N, np.nan)
ev[GC] = sub.eigenvector_centrality()
C = np.array(g.transitivity_local_undirected(mode="nan"))
core = np.array(g.coreness())
bt = np.full(N, np.nan)
bt[GC] = B[GC]
M = pd.DataFrame(
    dict(
        id=L.id,
        name=name,
        field=L.field,
        award_year=yr,
        partners=k,
        shared_works=s.astype(int),
        clustering=C,
        core=core,
        betweenness=bt,
        closeness=cl,
        eigenvector=ev,
    )
)
Mc = M[M.partners > 0]
cols = ["partners", "shared_works", "betweenness", "closeness", "eigenvector"]
gm = M.dropna(subset=["betweenness"])
O["spearman"] = gm[cols].corr("spearman").round(3).to_dict()
O["pearson"] = gm[cols].corr().round(3).to_dict()
O["tops"] = {c: [(a, round(float(b), 3)) for a, b in M.nlargest(10, c)[["name", c]].values] for c in cols}
O["eig_fields"] = M.nlargest(10, "eigenvector").field.tolist()
O["core_names"] = name[core == core.max()].tolist()
# ---- fields
cr = fld[E[:, 0]] != fld[E[:, 1]]
mix = np.zeros((4, 4), int)
for a, b in E:
    x, y = fld[a], fld[b]
    mix[x, y] += 1
    mix[y, x] += x != y
nf = np.bincount(fld, minlength=4)
O["mix"] = mix.tolist()
O["fields"] = {}
for f in range(4):
    a = fld == f
    t = mix[f, f]
    o = mix[f].sum() - t
    O["fields"][F[f]] = dict(
        n=int(nf[f]),
        isolated=int((k[a] == 0).sum()),
        within=int(t),
        out=int(o),
        density=float(t / (nf[f] * (nf[f] - 1) / 2)),
        cross_share=float(o / (2 * t + o)),
        clustering=float(np.nanmean(C[a])),
        mean_k=float(k[a & (k > 0)].mean()),
    )
O["pair_density"] = {f"{F[a]}-{F[b]}": float(mix[a, b] / (nf[a] * nf[b])) for a in range(4) for b in range(a + 1, 4)}
co = (yr[E[:, 0]] == yr[E[:, 1]]) & ~cr
O["corecipient"] = dict(n=int(co.sum()), cross_without=float(cr[~co].mean()))
Y = abs(yr[:, None] - yr[None]) <= 20
iu = np.triu(np.ones((N, N), bool), 1)
near = {}
for a in range(4):
    for b in range(a, 4):
        P = (fld[:, None] == a) & (fld[None] == b)
        P = (P | P.T) & Y & iu
        t = ((np.minimum(fld[E[:, 0]], fld[E[:, 1]]) == a) & (np.maximum(fld[E[:, 0]], fld[E[:, 1]]) == b) & (gap <= 20)).sum()
        near[f"{F[a]}-{F[b]}"] = float(t / P.sum())
O["near_density"] = near
O["near_share_ties"] = float((gap <= 20).mean())
ec = (fld[E[:, 0]] == 3) != (fld[E[:, 1]] == 3)
O["econ_out"] = [(name[a], name[b], int(x)) for (a, b), x in zip(E[ec], w[ec])]


# ---- isolation (main network and all ties)
def iso(kk, ex=None):
    i = kk == 0
    ds = np.arange(1900, 2030, 10)
    n = np.array([(dec == d).sum() for d in ds])
    c = np.array([(i & (dec == d)).sum() for d in ds])

    def ca(m):
        t = np.arange(len(ds))[m]
        nn, cc = n[m], c[m]
        p = cc.sum() / nn.sum()
        T = (t * (cc - nn * p)).sum()
        v = p * (1 - p) * ((nn * t * t).sum() - (nn * t).sum() ** 2 / nn.sum())
        return float(T / np.sqrt(v))

    q = np.array([[int((i & (fld == f)).sum()), int((~i & (fld == f)).sum())] for f in range(4)])
    late = yr >= 1970
    ls = np.array(
        [
            [int((i & late & (fld < 3)).sum()), int((~i & late & (fld < 3)).sum())],
            [int((i & late & (fld == 3)).sum()), int((~i & late & (fld == 3)).sum())],
        ]
    )
    return dict(
        n=int(i.sum()),
        dec=c.tolist(),
        den=n.tolist(),
        field_dec=[[int((i & (dec == d) & (fld == f)).sum()) for d in ds] for f in range(4)],
        z=ca(slice(None)),
        z_from1920=ca(slice(2, None)),
        chi4=[float(x) for x in stats.chi2_contingency(q)[:2]],
        chi3=[float(x) for x in stats.chi2_contingency(q[:3])[:2]],
        since1970=ls.tolist(),
        fisher=float(stats.fisher_exact(ls)[1]),
    )


O["isolation"] = dict(main=iso(k), all=iso(np.bincount(EA.ravel(), minlength=N)))
# ---- overlap by weight
nb = [set(g.neighbors(i)) for i in range(N)]
ov = np.array([len(nb[a] & nb[b]) / max(len((nb[a] | nb[b]) - {a, b}), 1) if len(nb[a] | nb[b]) > 2 else np.nan for a, b in E])
ok = ~np.isnan(ov)
O["overlap_weight"] = list(map(float, stats.spearmanr(ov[ok], w[ok])))
gr = [(1, 1), (2, 3), (4, 10), (11, 999)]
O["by_weight"] = [
    dict(
        n=int(((w >= a) & (w <= b)).sum()),
        cross=float(cr[(w >= a) & (w <= b)].mean()),
        overlap=float(np.nanmean(ov[(w >= a) & (w <= b)])),
    )
    for a, b in gr
]
# ---- threshold curve
O["threshold"] = []
for t in range(1, 21):
    m = w >= t
    z = summ(E[m], w[m])
    z["t"] = t
    b = bet(G(E[m]))
    r = stats.rankdata(-b, "min")
    z["ranks"] = {name[i]: int(r[i]) if b[i] > 0 else 0 for i in np.argsort(-B)[:8]}
    z["econ_in_giant"] = z["giant_fields"][3]
    h = G(E[m])
    mem = h.connected_components().membership
    top = np.bincount(mem).argmax()
    z["econ_link_ties"] = int(((fld[E[m][:, 0]] == 3) != (fld[E[m][:, 1]] == 3)).sum())
    O["threshold"].append(z)
# random removal of the same number of ties, as a yardstick
O["threshold_random"] = {
    t: np.percentile(
        [len(giant(G(E[rng.choice(len(E), int((w >= t).sum()), replace=False)]))) for _ in range(NREP)], [2.5, 50, 97.5]
    ).tolist()
    for t in range(2, 11)
}
# ---- broker ranks
top8 = np.argsort(-B)[:8]
R = {}
ranks = lambda b: stats.rankdata(-b, "min").astype(int)
R["main"] = ranks(B)
ba = bet(G(EA))
R["all"] = ranks(ba)
br = bet(G(E[w > 1]))
R["repeat"] = ranks(br)
bn = bet(G(E[gap <= 20]))
R["near20"] = ranks(bn)
# betweenness that counts only pairs of laureates who were both adults (25+) and alive in some common year
adult = np.minimum(dy[:, None], dy[None]) - np.maximum(by[:, None], by[None]) - 25 >= 1


@njit
def bet_pairs(ptr, adj, ok, n):
    b = np.zeros(n)
    for s in range(n):
        d = -np.ones(n, np.int64)
        sg = np.zeros(n)
        d[s] = 0
        sg[s] = 1
        q = np.empty(n, np.int64)
        q[0] = s
        h = 0
        t = 1
        while h < t:
            v = q[h]
            h += 1
            for x in adj[ptr[v] : ptr[v + 1]]:
                if d[x] < 0:
                    d[x] = d[v] + 1
                    q[t] = x
                    t += 1
                if d[x] == d[v] + 1:
                    sg[x] += sg[v]
        dl = np.zeros(n)
        for j in range(t - 1, 0, -1):
            v = q[j]
            c = (1.0 if ok[s, v] else 0.0) + dl[v]
            for x in adj[ptr[v] : ptr[v + 1]]:
                if d[x] == d[v] - 1:
                    dl[x] += sg[x] / sg[v] * c
            b[v] += dl[v]
    return b / 2


al = g.get_adjlist()
ptr = np.r_[0, np.cumsum([len(a) for a in al])].astype(np.int64)
adj = np.array([x for a in al for x in a], np.int64)
chk = bet_pairs(ptr, adj, np.ones((N, N), bool), N)
assert np.allclose((chk / ((len(GC) - 1) * (len(GC) - 2) / 2) * 100)[GC], B[GC], atol=1e-6)
gcm = np.zeros(N, bool)
gcm[GC] = 1
okp = adult & np.outer(gcm, gcm)
bc = bet_pairs(ptr, adj, okp, N)
R["overlapping_lives"] = ranks(bc)
O["pairs_overlap"] = float((okp & iu).sum() / (np.outer(gcm, gcm) & iu).sum())
# overlap that every tie of the main network allows
O["ties_adult_overlap"] = float(adult[E[:, 0], E[:, 1]].mean())
# bootstrap over works: each shared work redrawn, a tie survives if at least one of its works is drawn
own = np.repeat(np.arange(len(E)), w)
BR = np.empty((NREP * 2, 8), int)
gs = []
for r in range(NREP * 2):
    m = np.bincount(own[rng.integers(0, len(own), len(own))], minlength=len(E)) > 0
    b = bet(G(E[m]))
    BR[r] = ranks(b)[top8]
    gs.append(b.astype(bool).sum())
wt = lambda i: [
    int(((E == i).any(1) & (w == 1)).sum()),
    int(((E == i).any(1) & (w > 1) & (w < 5)).sum()),
    int(((E == i).any(1) & (w > 4)).sum()),
]
O["brokers"] = [
    dict(
        name=name[i],
        field=F[fld[i]],
        k=int(k[i]),
        bt=float(B[i]),
        ties=wt(i),
        **{
            q: (int(R[q][i]) if {"main": B, "all": ba, "repeat": br, "near20": bn, "overlapping_lives": bc}[q][i] > 0 else 0)
            for q in R
        },
        boot=[float(x) for x in np.percentile(BR[:, j], [2.5, 50, 97.5])],
        boot_top10=float((BR[:, j] <= 10).mean()),
    )
    for j, i in enumerate(top8)
]
O["broker_rank_corr"] = {
    q: float(stats.spearmanr(B[GC], {"all": ba, "repeat": br, "near20": bn, "overlapping_lives": bc}[q][GC])[0])
    for q in ("all", "repeat", "near20", "overlapping_lives")
}
# ---- cumulative network by year of award
O["cumulative"] = []
for y in range(1930, 2030, 10):
    y2 = min(y + 9, 2025)
    a = yr <= y2
    m = a[E[:, 0]] & a[E[:, 1]]
    h = G(E[m])
    kk = np.array(h.degree())
    q = giant(h)
    b = bet(h, q)
    O["cumulative"].append(
        dict(
            year=int(y2),
            laureates=int(a.sum()),
            ties=int(m.sum()),
            giant=len(q),
            share=float(len(q) / a.sum()),
            cross=float(cr[m].mean()),
            clustering=float(np.nanmean(h.transitivity_local_undirected(mode="nan"))),
            top=[(name[i], round(float(b[i]), 1)) for i in np.argsort(-b)[:3]],
        )
    )


# ---- communities
def louvain(h):
    return h.community_multilevel()


def part(e, ww=None):
    u = np.unique(e)
    h = G(e).induced_subgraph(u.tolist())
    return u, h


U, H = part(E)
nmi = lambda a, b: ig.compare_communities(list(map(int, a)), list(map(int, b)), method="nmi")
runs = [H.community_multilevel() for _ in range(100)]
best = max(runs, key=lambda c: c.modularity)
lei = [H.community_leiden(objective_function="modularity", n_iterations=-1) for _ in range(100)]
lb = max(lei, key=lambda c: c.modularity)
ff = fld[U]
O["communities"] = dict(
    Q=best.modularity,
    n=len(best),
    nmi=nmi(best.membership, ff),
    Q_range=[min(c.modularity for c in runs), max(c.modularity for c in runs)],
    n_range=[min(map(len, runs)), max(map(len, runs))],
    nmi_range=[min(nmi(c.membership, ff) for c in runs), max(nmi(c.membership, ff) for c in runs)],
    agree=np.percentile([nmi(c.membership, best.membership) for c in runs], [0, 50]).tolist(),
    leiden=dict(
        Q=lb.modularity,
        n=len(lb),
        nmi=nmi(lb.membership, ff),
        nmi_range=[min(nmi(c.membership, ff) for c in lei), max(nmi(c.membership, ff) for c in lei)],
        agree=nmi(lb.membership, best.membership),
    ),
    table=[
        [int(len(c))] + (100 * np.bincount(ff[c], minlength=4) / len(c)).round(1).tolist()
        for c in sorted(best, key=len, reverse=True)
        if len(c) >= 9
    ],
)
O["communities"]["repeat_Q"] = None


# ---- null models: edge swaps that keep every laureate's number of partners, within classes of ties
@njit
def swap(e, cls, nsw, seed, n):
    np.random.seed(seed)
    e = e.copy()
    A = np.zeros((n, n), np.bool_)
    m = len(e)
    for a, b in e:
        A[a, b] = A[b, a] = True
    done = 0
    for _ in range(nsw):
        i = np.random.randint(m)
        j = np.random.randint(m)
        if i == j:
            continue
        a, b = e[i]
        c, d = e[j]
        if np.random.random() < 0.5:
            c, d = d, c
        # new ties a-d, c-b ; allowed when class counts of tie types stay the same
        x1, x2 = sorted((cls[a], cls[b])), sorted((cls[c], cls[d]))
        y1, y2 = sorted((cls[a], cls[d])), sorted((cls[c], cls[b]))
        if not ((x1 == y1 and x2 == y2) or (x1 == y2 and x2 == y1)):
            continue
        if a == d or c == b or A[a, d] or A[c, b] or a == c or b == d:
            continue
        A[a, b] = A[b, a] = A[c, d] = A[d, c] = False
        A[a, d] = A[d, a] = A[c, b] = A[b, c] = True
        e[i, 0] = a
        e[i, 1] = d
        e[j, 0] = c
        e[j, 1] = b
        done += 1
    return e, done


ne = fld != 3


def stat(e, full=True):
    h = G(e)
    u = np.unique(e)
    hh = h.induced_subgraph(u.tolist())
    gc = giant(h)
    b = bet(h, gc)
    c = hh.community_multilevel()
    en = e[ne[e[:, 0]] & ne[e[:, 1]]]
    eo = e[~ne[e[:, 0]] & ~ne[e[:, 1]]]
    return (
        [
            np.nanmean(h.transitivity_local_undirected(mode="nan")),
            dassort(e),
            dassort(en),
            fassort(e),
            (fld[e[:, 0]] != fld[e[:, 1]]).mean(),
            c.modularity,
            nmi(c.membership, fld[u]),
            len(gc),
            h.induced_subgraph(gc).average_path_length(),
            np.sort(b)[-1],
            np.sort(b)[-8:].sum(),
        ]
        + [b[i] for i in top8]
        + [max(h.coreness())]
    )


SN = (
    ["clustering", "deg_assort", "deg_assort_noecon", "field_r", "cross", "Q", "nmi", "giant", "distance", "max_bt", "top8_bt"]
    + ["bt_" + name[i] for i in top8]
    + ["core"]
)
per = (yr - 1901) // 20
CL = {"degrees": np.zeros(N, int), "degrees+period": per, "degrees+field+period": fld * 10 + per}
obs = stat(E)
obs[5] = best.modularity
obs[6] = O["communities"]["nmi"]
O["null"] = {"observed": dict(zip(SN, map(float, obs)))}


def nullsum(X):
    X = np.array(X, float)
    return {
        q: dict(
            mean=float(X[:, j].mean()),
            lo=float(np.percentile(X[:, j], 2.5)),
            hi=float(np.percentile(X[:, j], 97.5)),
            z=float((obs[j] - X[:, j].mean()) / X[:, j].std()) if X[:, j].std() > 0 else None,
            p_hi=float((1 + (X[:, j] >= obs[j]).sum()) / (len(X) + 1)),
            p_lo=float((1 + (X[:, j] <= obs[j]).sum()) / (len(X) + 1)),
        )
        for j, q in enumerate(SN)
    }


key = lambda e: set(map(tuple, np.sort(e, 1).tolist()))
K0 = key(E)
for cn, cc in CL.items():
    X = []
    ch = []
    ndone = []
    for r in range(NREP):
        e, dn = swap(E.astype(np.int64), cc.astype(np.int64), 400000 if cn != "degrees" else 60000, int(rng.integers(2**31)), N)
        X.append(stat(e))
        ch.append(1 - len(K0 & key(e)) / len(E))
        ndone.append(dn)
    O["null"][cn] = nullsum(X)
    O["null"][cn]["changed"] = float(np.mean(ch))
    O["null"][cn]["swaps_per_tie"] = float(np.mean(ndone) / len(E))
    print(cn, O["null"][cn]["changed"], flush=True)
# labels of the prize field shuffled among laureates first honored in the same decade
X = []
mm = np.array(best.membership)
save = fld.copy()
for r in range(NREP * 10):
    q = save.copy()
    for d in np.unique(dec):
        i = np.where(dec == d)[0]
        q[i] = save[rng.permutation(i)]
    fld = q
    X.append((fassort(E), nmi(mm, q[U]) if r < NREP else np.nan))
fld = save
X = np.array(X)
O["null"]["labels_within_decade"] = dict(
    field_r=dict(
        mean=float(X[:, 0].mean()),
        hi=float(np.percentile(X[:, 0], 97.5)),
        max=float(X[:, 0].max()),
        z=float((O["versions"]["main"]["field_r"] - X[:, 0].mean()) / X[:, 0].std()),
    ),
    nmi=dict(mean=float(np.nanmean(X[:, 1])), max=float(np.nanmax(X[:, 1]))),
)
# ---- accounting: works with three or more laureates (identities, all ties)
O["multi"] = dict(excess_names=12813 - 2 * 6236, excess_pairs=int(wa.sum()) - 6236)
Mc.sort_values("betweenness", ascending=False).round(5).to_csv("data/laureate_measures.csv", index=False)
np.savez_compressed(
    "data/network_arrays.npz", E=E, w=w, field=fld, k=k, s=s, year=yr, decade=dec, birth=by, death=dy, id=L.id.values
)
json.dump({int(a): int(b) for a, b in zip(*np.unique(k[k > 0], return_counts=True))}, open("data/degree_counts.json", "w"))
json.dump(sorted(map(int, w), reverse=True), open("data/pair_weights.json", "w"))
json.dump(sorted(map(int, s[s > 0]), reverse=True), open("data/strength.json", "w"))
json.dump(
    O,
    open("data/network_results.json", "w"),
    indent=1,
    ensure_ascii=False,
    default=lambda o: o.item() if hasattr(o, "item") else str(o),
)
