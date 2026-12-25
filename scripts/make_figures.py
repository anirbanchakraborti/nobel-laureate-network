"""Step 6. Draws the figures into figs/ (PDF) and figs_600dpi/ (PNG) from the result tables in data/.

Run from the main folder: python scripts/make_figures.py [figure ...], for example: ... make_figures.py age migration
Fig. 1 is drawn by draw_coauthor_network.py. If its input is missing, ego() sets the text and key around the
drawing in source_images/ instead.
"""

import json, os, numpy as np, matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Patch
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from PIL import Image
from scipy.special import zeta
import glob, sys
import pandas as pd
from common import COLORS as C, DERIVED, FIELDS as F

for f in glob.glob("/usr/share/texmf/fonts/opentype/public/tex-gyre/texgyretermes-*.otf"):
    fm.fontManager.addfont(f)
mpl.rcParams.update(
    {
        "font.family": ["TeX Gyre Termes", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "font.size": 8.5,
        "axes.titlesize": 9,
        "axes.labelsize": 8.5,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "legend.fontsize": 8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.6,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "legend.frameon": False,
        "pdf.fonttype": 42,
        "axes.edgecolor": "#444",
        "savefig.dpi": 450,
    }
)
INK = "#222"
MUT = "#666"
GRID = "#e6e6e6"
W = 5.7
RES = json.load(open("data/network_results.json"))
REL = json.load(open("data/relational_results.json"))
DIST = json.load(open("data/distribution_results.json"))
MAIN = RES["versions"]["main"]
TESTS = json.load(open("data/tie_tests.json"))
os.makedirs("figs", exist_ok=True)
os.makedirs("figs_600dpi", exist_ok=True)


def save(fig, n):  # vector PDF for LaTeX and a 600 dpi PNG
    fig.savefig(
        f"figs/{n}.pdf", bbox_inches="tight", pad_inches=0.03, dpi=600, metadata={"CreationDate": None}
    )  # same file in every run
    fig.savefig(f"figs_600dpi/{n}.png", bbox_inches="tight", pad_inches=0.03, dpi=600)
    plt.close(fig)


def tag(ax, s, x=-0.02, y=1.04):
    ax.text(x, y, f"({s})", transform=ax.transAxes, fontweight="bold", fontsize=9.5, ha="right", va="bottom")


def pipeline():
    fig, ax = plt.subplots(figsize=(W, 3.55))
    ax.set(xlim=(0, 100), ylim=(0, 62))
    ax.axis("off")
    B = "#1f4e79"

    def box(x, y, w, h, big, small, fc, ec, tc=INK, fs=12.5):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=1.1", fc=fc, ec=ec, lw=0.9))
        ax.text(x + w / 2, y + h * 0.69, big, ha="center", va="center", fontsize=fs, fontweight="bold", color=tc)
        ax.text(x + w / 2, y + h * 0.3, small, ha="center", va="center", fontsize=8, color=tc, linespacing=1.1)

    def arrow(p, q):
        ax.annotate(
            "", q, p, arrowprops=dict(arrowstyle="-|>,head_width=.18,head_length=.35", lw=1, color=B, shrinkA=0, shrinkB=0)
        )

    w = 20.5
    xs = [0, 26.5, 53, 79.5]
    y = 40
    h = 15.5
    ax.text(0, 59.6, "Works and pairs", fontsize=9, fontweight="bold", color=B)
    ax.text(0, 25.6, "Position of the 757 laureates", fontsize=9, fontweight="bold", color="#7a4a12")
    T = [
        ("245,523", "works linked to\n757 laureates"),
        ("222,404", "works after\nscreening"),
        ("6,236", "works with two or\nmore laureates"),
        ("1,221", "pairs without\ndoubtful dates"),
    ]
    for i, (x, t) in enumerate(zip(xs, T)):
        last = i == 3
        box(x, y, w, h, *t, B if last else "#eaf1f8", B, "w" if last else INK)
    for x in xs[:3]:
        arrow((x + w, y + h / 2), (x + 26.5, y + h / 2))
    for x, t in zip(
        (23.5, 50, 76.5),
        ("23,119 removed\nby type or by hand", "one laureate\nonly: 216,168", "1,288 pairs, of which\n67 set aside"),
    ):
        ax.text(x, y - 1.6, t, ha="center", va="top", fontsize=7.2, color=MUT, linespacing=1.1)
    y = 7
    # bar proportional to laureates
    ax.add_patch(plt.Rectangle((0, y + 8.2), 100 * 557 / 757, 7.6, fc=B, ec="w", lw=1))
    ax.add_patch(plt.Rectangle((100 * 557 / 757, y + 8.2), 100 * 31 / 757, 7.6, fc="#6f9fd0", ec="w", lw=1))
    ax.add_patch(plt.Rectangle((100 * 588 / 757, y + 8.2), 100 * 169 / 757, 7.6, fc="#d9b48a", ec="w", lw=1))
    ax.text(
        38, y + 12, "557 in the largest component (73.6%)", ha="center", va="center", color="w", fontsize=9, fontweight="bold"
    )
    ax.text(
        100 * (588 + 84.5) / 757,
        y + 12,
        "169 isolated\n(22.3%)",
        ha="center",
        va="center",
        fontsize=8,
        fontweight="bold",
        linespacing=1.05,
    )
    ax.annotate(
        "31 in small groups\n(4.1%)",
        (100 * 572.5 / 757, y + 8.1),
        (100 * 572.5 / 757, y + 2.2),
        ha="center",
        va="top",
        fontsize=8,
        linespacing=1.1,
        arrowprops=dict(arrowstyle="-", lw=0.7, color=MUT, shrinkB=0),
    )
    ax.plot([0.2, 0.2, 100 * 588 / 757 - 0.2, 100 * 588 / 757 - 0.2], [y + 7.2, y + 5.9, y + 5.9, y + 7.2], color=B, lw=0.9)
    ax.text(32, y + 4.6, "588 laureates have at least one tie (77.7%)", ha="center", va="top", fontsize=8.4, color=B)
    save(fig, "fig_pipeline")


def network():
    ROT = 0
    import igraph as ig, random, pandas as pd
    from matplotlib.collections import LineCollection
    import matplotlib.patheffects as pe

    Z = np.load("data/network_arrays.npz")
    E0, fl0, k0, w = Z["E"], Z["field"], Z["k"], Z["w"]
    on = np.where(k0 > 0)[0]
    re_ = -np.ones(len(k0), int)
    re_[on] = np.arange(len(on))
    E, fl, k, ID = re_[E0], fl0[on], k0[on], Z["id"][on]
    n = len(k)
    g = ig.Graph(n=n, edges=E.tolist())
    mem = np.array(g.connected_components().membership)
    big = np.bincount(mem).argmax()
    gc = np.where(mem == big)[0]
    pos = np.zeros((n, 2))
    cr = fl[E[:, 0]] != fl[E[:, 1]]
    nt = [int(((~cr) & (fl[E[:, 0]] == f)).sum()) for f in range(4)]
    assert nt == [235, 192, 230, 310] and cr.sum() == 254 and len(gc) == 557
    random.seed(11)
    ig.set_random_number_generator(random)
    h = g.induced_subgraph(gc)
    L = np.array(h.layout_kamada_kawai(maxiter=60000).coords)
    L -= np.median(L, 0)
    # open up the crowded middle: replace radius by a mix of radius and rank of radius, then push overlapping dots apart
    rr = np.hypot(*L.T)
    rk = np.argsort(np.argsort(rr)) / len(rr)
    L = L / np.maximum(rr, 1e-9)[:, None] * (0.45 * rr / rr.max() + 0.55 * np.sqrt(rk))[:, None]
    rad = 0.0085 + 0.0052 * np.sqrt(k[gc])
    for _ in range(260):
        d = L[:, None] - L[None]
        q = np.hypot(d[..., 0], d[..., 1]) + np.eye(len(L))
        o = np.maximum(rad[:, None] + rad[None] + 0.004 - q, 0)
        np.fill_diagonal(o, 0)
        L += (d / q[..., None] * o[..., None]).sum(1) * 0.35
    L *= 1.06 / np.hypot(*L.T).max()
    L = L @ np.array([[np.cos(ROT), -np.sin(ROT)], [np.sin(ROT), np.cos(ROT)]])
    pos[gc] = L
    fig = plt.figure(figsize=(W + 0.6, 7.35))
    ax = fig.add_axes([0, 0.135, 1, 0.865])
    ax.axis("off")
    ax.set_aspect("equal")
    col = [C[f] for f in F]
    iso = [RES["fields"][f]["isolated"] for f in F]
    small = [np.where(mem == c)[0] for c in range(mem.max() + 1) if c != big]
    assert sum(map(len, small)) == 31
    SN = ["Physics", "Chemistry", "Medicine", "Economics"]
    gap = 0.07
    tot = sum(iso) + len(small) * 1.6
    t = np.pi / 2
    for f in (0, 1, 2, 3):
        cs = [c for c in small if fl[c[0]] == f]
        t0 = t
        step = (2 * np.pi - 4 * gap) / tot
        for q in range(iso[f]):
            t += step
            R = 1.2 + 0.065 * (q % 2)
            ax.plot(R * np.cos(t), R * np.sin(t), "o", ms=3.6, mfc="w", mec=col[f], mew=0.8)
        for c in cs:
            t += 1.6 * step
            for x, p in enumerate(c):
                a = t + (0.0 if len(c) == 2 else 0.03 * (x - 1))
                R = (1.19 + 0.085 * x) if len(c) == 2 else 1.19 + 0.085 * (x % 2)
                pos[p] = R * np.array([np.cos(a), np.sin(a)])
        m = (t0 + t + step) / 2
        hx, hy = (1.33 + 0.09 * abs(np.sin(m))) * np.cos(m), (1.33 + 0.09 * abs(np.sin(m))) * np.sin(m)
        ax.text(
            hx,
            hy,
            f"{SN[f]}\n{iso[f]} isolated",
            ha="left" if hx > 0.15 else "right" if hx < -0.15 else "center",
            va="center",
            fontsize=8,
            color=col[f],
            fontweight="bold",
            linespacing=1.1,
        )
        t += step * 0 + gap
    lw = 0.35 + 0.36 * np.log2(w)
    for m, al, z in ((cr, 0.30, 1), (~cr, 0.42, 1.5)):
        ax.add_collection(
            LineCollection(
                pos[E[m]],
                linewidths=lw[m],
                colors=["#b800b8" if x else col[fl[q[0]]] for x, q in zip(cr[m], E[m])],
                alpha=al,
                zorder=z,
                capstyle="round",
            )
        )
    size = lambda v: 7 + 6.2 * np.asarray(v)
    ax.scatter(*pos.T, s=size(k), c=[col[f] for f in fl], edgecolors="w", linewidths=0.45, zorder=3)
    M = pd.read_csv("data/laureate_measures.csv").set_index("name").id
    at = {v: i for i, v in enumerate(ID)}
    lab = []
    for nme, sh in LABELS:
        q = at[M[nme]]
        lab.append([np.arctan2(pos[q][1], pos[q][0]), q, sh])
    lab.sort()
    A = np.array([l[0] for l in lab])
    for _ in range(300):  # spread the name labels around the circle
        d = np.diff(np.r_[A, A[0] + 2 * np.pi])
        o = np.maximum(0.42 - d, 0) * 0.25
        A -= o
        A += np.roll(o, 1)
    for (a0, q, sh), t in zip(lab, A):
        p = pos[q]
        ax.annotate(
            sh,
            p,
            (1.1 * np.cos(t), 1.1 * np.sin(t)),
            fontsize=8,
            fontweight="bold",
            zorder=6,
            ha="center",
            va="center",
            arrowprops=dict(
                arrowstyle="-",
                lw=0.8,
                color="#222",
                shrinkA=1,
                shrinkB=0,
                path_effects=[pe.withStroke(linewidth=2.2, foreground="w")],
            ),
            path_effects=[pe.withStroke(linewidth=2.6, foreground="w")],
        )
        ax.scatter(*p, s=size(k[q]) + 6, c=col[fl[q]], edgecolors="#f5a800", linewidths=1.5, zorder=7)
    ax.set(xlim=(-1.62, 1.62), ylim=(-1.52, 1.5))
    l1 = fig.legend(
        handles=[
            Line2D([], [], marker="o", color=C[f], lw=1.6, ms=5.5, label=f"{f} ({N[f]} laureates, {nt[i]} ties)")
            for i, f in enumerate(F)
        ]
        + [
            Line2D([], [], color="#b800b8", lw=1.6, label="Tie between two fields (254 ties)"),
            Line2D([], [], marker="o", color="w", mfc="w", mec="#444", ms=5, label="Isolated laureate (169)"),
        ],
        loc="lower left",
        bbox_to_anchor=(0.0, 0.0),
        fontsize=7.8,
        labelspacing=0.35,
    )
    fig.legend(
        handles=[Line2D([], [], marker="o", ls="", color="#777", ms=np.sqrt(float(size(v))), label=str(v)) for v in (1, 10, 27)],
        loc="lower left",
        bbox_to_anchor=(0.545, 0.0),
        title="Dot: partners",
        title_fontsize=7.8,
        fontsize=7.8,
        labelspacing=0.7,
    )
    fig.legend(
        handles=[Line2D([], [], color="#777", lw=0.35 + 0.36 * np.log2(v), label=str(v)) for v in (1, 16, 256)],
        loc="lower left",
        bbox_to_anchor=(0.76, 0.0),
        title="Line: shared works",
        title_fontsize=7.8,
        fontsize=7.8,
        labelspacing=0.7,
    )
    save(fig, "fig_laureate_network")


LABELS = [
    ("Kenneth J. Arrow", "Arrow"),
    ("David Baltimore", "Baltimore"),
    ("Robert M. Solow", "Solow"),
    ("Thomas C. Schelling", "Schelling"),
    ("Daron Acemoglu", "Acemoglu"),
    ("Isamu Akasaki", "Akasaki–Amano"),
    ("Michel Mayor", "Mayor–Queloz"),
    ("Michael S. Brown", "Brown–Goldstein"),
]

# counts printed in the second draft
ISO = dict(zip(F, RES["isolation"]["main"]["field_dec"]))
DEN = np.array([33, 23, 33, 38, 30, 54, 59, 79, 75, 77, 99, 97, 60])
N = dict(zip(F, [229, 197, 232, 99]))


def wilson(k, n, z=1.96):
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / 2 / n) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / 4 / n / n) / d
    return 100 * (c - h), 100 * (c + h)


def isolation():
    d = np.arange(1900, 2030, 10)
    k = np.sum([ISO[f] for f in F], 0)
    p = 100 * k / DEN
    lo, hi = wilson(k, DEN)
    fig = plt.figure(figsize=(W, 4.5))
    gs = fig.add_gridspec(2, 1, height_ratios=[1.35, 1], hspace=0.45)
    ax = fig.add_subplot(gs[0])
    ax.bar(d, p, width=7.4, color="#2f5f9e")
    ax.bar(d[-1:], p[-1:], width=7.4, color="#8fb0d6", hatch="///", edgecolor="w", lw=0)
    ax.errorbar(d, p, [p - lo, hi - p], fmt="none", ecolor="#777", elinewidth=0.8, capsize=2)
    ax.axhline(100 * 169 / 757, color="#b5481c", lw=0.9, ls="--")
    ax.text(2026, 33, "dashed line: all decades, 22.3%", fontsize=7.6, color="#8a3412", ha="right")
    for x, q, m, h in zip(d, k, DEN, hi):
        ax.text(x, h + 1.5, f"{q}/{m}", ha="center", fontsize=7.4, color=INK)
    ax.set(
        ylim=(0, 94),
        xlim=(1894, 2027),
        xlabel="Decade of first award",
        ylabel="Isolated laureates (%)",
        xticks=d,
        xticklabels=[f"{x}s" for x in d],
    )
    ax.grid(axis="y", color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    tag(ax, "a")
    g = gs[1].subgridspec(1, 2, width_ratios=[2.6, 1], wspace=0.42)
    gg = g[0].subgridspec(1, 4, wspace=0.14)
    SN = ["Physics", "Chemistry", "Medicine", "Economics"]
    for i, f in enumerate(F):
        a = fig.add_subplot(gg[i])
        a.bar(d, ISO[f], width=7.6, color=C[f])
        a.set(ylim=(0, 11.2), xlim=(1893, 2027), xticks=[1920, 2000], yticks=[0, 3, 6, 9])
        a.set_title(f"{SN[i]} ({sum(ISO[f])})", fontsize=7.4)
        a.tick_params(axis="x", labelsize=7.2)
        a.grid(axis="y", color=GRID, lw=0.6)
        a.set_axisbelow(True)
        if i:
            a.set_yticklabels([])
        else:
            a.set_ylabel("Isolated laureates")
            tag(a, "b", x=-0.2, y=1.06)
        if i == 1:
            a.set_xlabel("Decade of first award", x=1.07)
    b = fig.add_subplot(g[1])
    for i, f in enumerate(F):
        q = sum(ISO[f])
        l, h = wilson(q, N[f])
        b.plot([l, h], [i, i], color=C[f], lw=1.6)
        b.plot(100 * q / N[f], i, "o", color=C[f], ms=5)
        b.text(100 * q / N[f], i - 0.2, f"{100*q/N[f]:.1f}%", ha="center", va="bottom", fontsize=7.6)
    b.set(yticks=range(4), yticklabels=SN, xlim=(0, 33), ylim=(3.5, -0.75), xlabel="Isolated (%)", xticks=[0, 10, 20, 30])
    b.grid(axis="x", color=GRID, lw=0.6)
    b.set_axisbelow(True)
    tag(b, "c")
    save(fig, "fig_isolation")


def brokers():
    import pandas as pd

    M = pd.read_csv("data/laureate_measures.csv").dropna(subset=["betweenness"])
    R = RES["brokers"]
    SH_ = {
        "David Baltimore": "David Baltimore",
        "Kenneth J. Arrow": "Kenneth Arrow",
        "Fritz Lipmann": "Fritz Lipmann",
        "Isidor Isaac Rabi": "Isidor Rabi",
        "Hans Bethe": "Hans Bethe",
        "Philip W. Anderson": "Philip Anderson",
        "Linus Pauling": "Linus Pauling",
        "Otto Meyerhof": "Otto Meyerhof",
    }
    fig = plt.figure(figsize=(W, 6.2))
    gs = fig.add_gridspec(2, 1, height_ratios=[1.25, 1], hspace=0.52)
    ax = fig.add_subplot(gs[0])
    for f in F:
        m = M.field == f
        ax.scatter(M.partners[m], M.betweenness[m], s=9, color=C[f], alpha=0.7, lw=0, zorder=2)
    OFF = {
        "David Baltimore": (-0.5, 0, "right"),
        "Kenneth J. Arrow": (-0.5, 0, "right"),
        "Fritz Lipmann": (-0.4, 0.35, "right"),
        "Isidor Isaac Rabi": (-0.0, 1.05, "center"),
        "Hans Bethe": (0.4, 0.2, "left"),
        "Philip W. Anderson": (-0.4, -0.1, "right"),
        "Linus Pauling": (0.4, 0.2, "left"),
        "Otto Meyerhof": (-0.4, 0.1, "right"),
    }
    for b in R:
        x, y = b["k"], b["bt"]
        dx, dy, ha = OFF[b["name"]]
        ax.text(x + dx, y + dy, SH_[b["name"]], ha=ha, va="center", fontsize=8.5)
        ax.plot(x, y, "o", ms=5, color=C[b["field"]], mec="w", mew=0.5, zorder=3)
    ax.set(xlabel="Number of laureate partners", ylabel="Betweenness (% of other pairs)", xlim=(-0.3, 28.6), ylim=(-0.6, 20.6))
    ax.legend(handles=[Line2D([], [], marker="o", ls="", color=C[f], ms=4.5, alpha=0.8, label=f) for f in F], loc="upper left")
    tag(ax, "a")
    b = fig.add_subplot(gs[1])
    cols = ["main", "all", "overlapping_lives", "near20", "repeat"]
    hd = [
        "Main\nnetwork",
        "All\nties",
        "Overlapping\nlives",
        "Awards within\n20 years",
        "Repeated\nties only",
        "Resampled\nworks",
    ]
    for i, q in enumerate(R):
        for j, c in enumerate(cols + ["boot"]):
            if c == "boot":
                l, m, h = q["boot"]
                v = round(m)
                t = f"{l:.0f}–{h:.0f}"
                good = h <= 10
            else:
                v = q[c]
                t = str(v) if v else "outside"
                good = 0 < v <= 10
            b.add_patch(
                plt.Rectangle(
                    (j + 0.03, i + 0.07),
                    0.94,
                    0.86,
                    fc="#cfe0f3" if good else "#f4f4f4" if v else "#fff",
                    ec="#bbb" if not v else "none",
                    lw=0.6,
                )
            )
            b.text(
                j + 0.5,
                i + 0.52,
                t,
                ha="center",
                va="center",
                fontsize=8.8 if t != "outside" else 7.6,
                color=INK if good else MUT,
                fontweight="bold" if good else "normal",
            )
    b.set(
        xlim=(0, 6),
        ylim=(8, 0),
        yticks=np.arange(8) + 0.5,
        yticklabels=[SH_[q["name"]] for q in R],
        xticks=np.arange(6) + 0.5,
        xticklabels=hd,
    )
    b.xaxis.tick_top()
    b.tick_params(length=0, labelsize=8.3)
    [q.set_visible(False) for q in b.spines.values()]
    b.get_yticklabels()[0].set_fontweight("bold")
    tag(b, "b", x=-0.17, y=1.06)
    save(fig, "fig_brokers")


SH = ["Physics", "Chemistry", "Medicine", "Economics"]


def heat(ax, M, fmt, cmap, norm, xl, yl):
    M = np.array(M, float)
    ax.imshow(M, cmap=cmap, norm=norm, aspect="auto")
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            r, g, b, _ = cmap(norm(M[i, j]))
            ax.text(
                j,
                i,
                fmt(M[i, j]),
                ha="center",
                va="center",
                fontsize=8.3,
                color="white" if 0.3 * r + 0.59 * g + 0.11 * b < 0.55 else INK,
            )
    ax.set(xticks=range(len(xl)), xticklabels=xl, yticks=range(len(yl)), yticklabels=yl)
    ax.tick_params(length=0)
    [s.set_visible(False) for s in ax.spines.values()]
    ax.set_xticks(np.arange(len(xl) + 1) - 0.5, minor=True)
    ax.set_yticks(np.arange(len(yl) + 1) - 0.5, minor=True)
    ax.grid(which="minor", color="w", lw=1.4)
    ax.tick_params(which="minor", length=0)


seq = LinearSegmentedColormap.from_list("s", ["#f3f7fc", "#9dc0e6", "#2f6fb3", "#123a6b"])


def mixing():
    fig, ax = plt.subplots(figsize=(W * 0.62, 2.5))
    heat(ax, RES["mix"], lambda v: f"{v:.0f}", seq, plt.Normalize(0, 330), SH, SH)
    save(fig, "fig_mixing")


def communities():
    T = RES["communities"]["table"]
    lead = [int(np.argmax(t[1:])) for t in T]
    o = sorted(range(len(T)), key=lambda i: ({3: 0, 0: 1, 1: 2, 2: 3}[lead[i]], -T[i][1 + lead[i]]))
    allc = [176 - 6, 153, 173, 92]
    n = np.array([229 - 59, 197 - 44, 232 - 59, 99 - 7])
    assert n.sum() == 588
    M = np.array([[T[i][1 + f] for i in o] + [100 * n[f] / 588] for f in (3, 0, 1, 2)])
    fig, ax = plt.subplots(figsize=(W, 1.85))
    heat(
        ax,
        M,
        lambda v: f"{v:.0f}",
        seq,
        plt.Normalize(0, 100),
        [f"{i+1}\n{T[i][0]}" for i in o] + ["All\n588"],
        ["Economics", "Physics", "Chemistry", "Medicine"],
    )
    ax.axvline(len(T) - 0.5, color=INK, lw=1.4)
    ax.set_xlabel("Community (upper number) and number of laureates (lower number)")
    save(fig, "fig_communities")


def ego():
    if (DERIVED / "coauthor_ties.parquet").exists():
        import draw_coauthor_network

        return draw_coauthor_network.main()
    im = Image.open("source_images/ego_network.png").convert("RGB")
    a = np.asarray(im).copy()  # drawing supplied by the authors; its text is replaced by type
    for x0, y0, x1, y1 in ((0, 0, 833, 40), (20, 186, 146, 228), (688, 194, 785, 220), (52, 650, 146, 692), (688, 658, 762, 684)):
        a[y0:y1, x0:x1] = 255
    a = a[105:770, 60:775]
    im = Image.fromarray(a)
    im = im.resize((im.size[0] * 4, im.size[1] * 4), Image.LANCZOS)
    fig = plt.figure(figsize=(W + 0.6, 6.55))
    ax = fig.add_axes([0.02, 0.105, 0.96, 0.895])
    ax.imshow(im, extent=(60, 775, 770, 105), interpolation="none")
    ax.axis("off")
    ax.set(xlim=(20, 815), ylim=(770, 100))
    for t, x, y, ha, c in (
        ("Physiology or\nMedicine", 128, 170, "right", C[F[2]]),
        ("Chemistry", 700, 190, "left", C[F[1]]),
        ("Economic\nSciences", 138, 672, "right", C[F[3]]),
        ("Physics", 705, 672, "left", C[F[0]]),
    ):
        ax.text(x, y, t, ha=ha, va="center", fontsize=11, fontweight="bold", color=c, linespacing=1.05)
    dot = lambda c, l, ms=6: Line2D([], [], marker="o", ls="", color=c, ms=ms, label=l)
    fig.legend(
        handles=[dot(C[f], f) for f in F]
        + [
            Line2D([], [], color="#b800b8", lw=1.8, label="Tie between laureates of two fields"),
            dot("#53626e", "Coauthor of two or more laureates (33,593)", 5),
            dot("#c2c8cd", "Coauthor of one laureate (232,156)", 5),
        ],
        loc="lower center",
        ncol=2,
        columnspacing=2.2,
        handletextpad=0.6,
        fontsize=8.6,
        labelspacing=0.35,
        bbox_to_anchor=(0.5, -0.02),
    )
    save(fig, "fig_ego_network")


def pairs():  # maximum likelihood after Clauset, Shalizi and Newman (2009); the line is the same fit in both panels
    w = np.sort(json.load(open("data/pair_weights.json")))[::-1].astype(float)
    n = len(w)
    al = DIST["works"]["power_law"]["par"][0]
    lo, hi = DIST["works"]["power_law"]["ci"][0]
    rng = np.random.default_rng(1)
    g = np.arange(1, 1000001.0)
    S = lambda x, a=al: zeta(a, x) / zeta(a, 1)
    cdf = np.cumsum(g**-al) / zeta(al, 1)
    sim = np.sort(np.minimum(np.searchsorted(cdf, rng.random((4000, n))) + 1, 1e6), 1)[
        :, ::-1
    ]  # samples of the same size drawn from the fitted law
    fig, ax = plt.subplots(1, 2, figsize=(W + 0.5, 3.15), gridspec_kw=dict(wspace=0.31))
    a, b = ax
    r = np.arange(1, n + 1)
    q = np.percentile(sim, [2.5, 97.5], 0)
    band = "#d9dde2"
    col = "#2b6cb0"
    a.fill_between(r, q[0], q[1], color=band, lw=0, label="95% range of samples\nfrom the fitted law")
    a.loglog(r, w, "o", ms=3.6, color=col, mew=0, alpha=0.85, label="Laureate pairs", zorder=3)
    x = np.unique(np.round(np.logspace(0, 4.2, 300)))
    a.plot(n * S(x), x, color=INK, lw=1.5, ls="--", label="Power law, $x_{\\min}=1$", zorder=4)
    a.set(xlim=(0.75, 2400), ylim=(0.7, 2e4), xlabel="Rank of pair, $r$", ylabel="Shared works, $w$")
    a.annotate(
        "Akasaki–\nAmano (637)", (1, 637), (1.15, 5.5), fontsize=8, arrowprops=dict(arrowstyle="-", lw=0.6, color=MUT, shrinkB=3)
    )
    a.legend(loc="upper right", fontsize=8, labelspacing=0.35, borderaxespad=0.2)
    tag(a, "a", x=-0.1)
    x = np.unique(np.round(np.logspace(0, 3.15, 160)))
    P = np.array([(sim >= v).mean(1) for v in x])
    q = np.percentile(P, [2.5, 97.5], 1)
    b.fill_between(x, np.maximum(q[0], 1e-5), q[1], color=band, lw=0)
    b.loglog(np.unique(w), [(w >= v).mean() for v in np.unique(w)], "o", ms=4, color=col, mew=0, zorder=3)
    b.plot(x, S(x), color=INK, lw=1.5, ls="--", zorder=4)
    b.set(xlim=(0.8, 1400), ylim=(4e-4, 1.6), xlabel="Shared works, $w$", ylabel="Fraction of pairs with at least $w$")
    b.annotate(
        "Akasaki–\nAmano (637)",
        (637, 1 / n),
        (420, 0.022),
        fontsize=8,
        ha="center",
        linespacing=1.05,
        arrowprops=dict(arrowstyle="-", lw=0.6, color=MUT, shrinkB=3),
    )
    R = DIST["works"]["power_law"]
    b.text(
        0.04,
        0.05,
        f"$\\hat{{\\alpha}}={al:.2f}$  [{lo:.2f}, {hi:.2f}]\n$\\hat{{x}}_{{\\min}}=1$,  $n=1{{,}}221$\n$D={R['D']:.3f}$,  $p={R['p']:.2f}$",
        transform=b.transAxes,
        fontsize=8.6,
        linespacing=1.45,
        va="bottom",
    )
    tag(b, "b", x=-0.1)
    save(fig, "fig_pairs")


def threshold():
    T = RES["threshold"][:6]
    x = np.arange(1, 7)
    fig, ax = plt.subplots(1, 2, figsize=(W, 2.75), gridspec_kw=dict(wspace=0.34))
    a, b = ax
    g = [t["giant"] for t in T]
    chance = {
        k: np.array([[557] * 3] + [TESTS["weak_ties"][k]["levels"][str(v)]["chance"] for v in x[1:]])
        for k in ("shuffled", "shuffled_within_fields")
    }
    q = chance["shuffled"]
    a.fill_between(x, q[:, 1], q[:, 2], color="#d9d9d9", lw=0)
    a.plot(x, q[:, 0], color="#7a7a7a", lw=1.3, ls="--", label="Joint works shuffled")
    a.plot(x, chance["shuffled_within_fields"][:, 0], color="#c2622d", lw=1.3, ls=":", label="Shuffled within field pairs")
    a.plot(x, g, "o-", color="#123a6b", lw=1.8, ms=5, label="Observed")
    for i in range(4):
        a.annotate(
            str(g[i]),
            (x[i], g[i]),
            (-7 if i else -2, -10 if i else 7),
            textcoords="offset points",
            fontsize=8,
            color="#123a6b",
            fontweight="bold",
            ha="right" if i else "left",
        )
    a.set(xlabel="Minimum number of shared works", ylabel="Laureates in largest component", ylim=(0, 620), xticks=x)
    a.grid(axis="y", color=GRID, lw=0.6)
    a.set_axisbelow(True)
    a.legend(loc="upper right", fontsize=7.4, labelspacing=0.3, handlelength=1.6)
    tag(a, "a")
    k = 4
    bot = np.zeros(k)
    X = np.arange(k)
    comp = [(t["giant"], t["giant_fields"]) for t in T[:k]]
    for f in range(4):
        v = np.array([c[1][f] for c in comp], float)
        b.bar(X - 0.21, v, bottom=bot, width=0.38, color=C[F[f]], edgecolor="w", lw=0.6)
        bot += v
    sec = [None, T[1]["second_fields"], T[2]["second_fields"], T[3]["second_fields"]]
    bot = np.zeros(k)
    for f in range(4):
        v = np.array([0 if c is None else c[f] for c in sec], float)
        b.bar(X + 0.21, v, bottom=bot, width=0.38, color=C[F[f]], edgecolor="w", lw=0.6, alpha=0.55)
        bot += v
    for i in range(k):
        b.text(i - 0.21, comp[i][0] + 8, str(comp[i][0]), ha="center", fontsize=8, fontweight="bold")
        if sec[i]:
            b.text(i + 0.21, sum(sec[i]) + 8, str(sum(sec[i])), ha="center", fontsize=8, color=MUT)
    b.set(xticks=X, xticklabels=["1", "2", "3", "4"], xlabel="Minimum number of shared works", ylabel="Laureates", ylim=(0, 620))
    b.grid(axis="y", color=GRID, lw=0.6)
    b.set_axisbelow(True)
    b.legend(handles=[Patch(color=C[f], label=n) for f, n in zip(F, SH)], loc="upper right", fontsize=7.8, labelspacing=0.25)
    tag(b, "b")
    save(fig, "fig_threshold")


def growth():
    G = RES["cumulative"]
    x = np.arange(len(G))
    lab = [str(c["year"]) for c in G]
    fig, ax = plt.subplots(1, 2, figsize=(W, 2.5), gridspec_kw=dict(wspace=0.32))
    a, b = ax
    a.bar(x, [c["laureates"] for c in G], color="#dfe5ea", width=0.76, label="All laureates")
    a.bar(x, [c["giant"] for c in G], color="#2f5f9e", width=0.76, label="In largest component")
    for i, c in enumerate(G):
        a.text(i, c["giant"] + 9, f"{100*c['share']:.0f}%", ha="center", fontsize=7.6, color="#123a6b")
    a.set(xticks=x, xticklabels=lab, ylabel="Laureates", xlabel="Laureates honored up to")
    a.tick_params(axis="x", rotation=45)
    a.legend(loc="upper left", fontsize=7.8)
    tag(a, "a")
    b.plot(x, [100 * c["cross"] for c in G], "o-", color="#b800b8", ms=4, label="Ties across fields")
    b.plot(x, [100 * c["clustering"] for c in G], "s-", color="#2f5f9e", ms=4, label="Mean clustering coefficient")
    b.set(xticks=x, xticklabels=lab, ylim=(0, 56), ylabel="Percent", xlabel="Laureates honored up to")
    b.tick_params(axis="x", rotation=45)
    b.grid(axis="y", color=GRID, lw=0.6)
    b.set_axisbelow(True)
    b.legend(loc="lower left", fontsize=7.8)
    tag(b, "b")
    save(fig, "fig_growth")


def timing():
    T = pd.read_csv("data/timing_by_field.csv").sort_values("percent_up_to_award", kind="stable")
    T = pd.concat([T[T.field != "All fields"], T[T.field == "All fields"]])
    rows = list(T.itertuples(index=False, name=None))
    fig, ax = plt.subplots(figsize=(W, 2.0))
    Y = [0, 1, 2, 3, 4.35]
    for y, (f, n, p) in zip(Y, rows):
        ax.barh(y, p, color="#2f5f9e", height=0.68)
        ax.barh(y, 100 - p, left=p, color="#e3a36f", height=0.68, edgecolor="w", lw=1)
        ax.text(p / 2, y, f"{p:.1f}%", ha="center", va="center", color="w")
        ax.text(p + (100 - p) / 2, y, f"{100-p:.1f}%", ha="center", va="center", color=INK)
    ax.set(
        yticks=Y,
        yticklabels=[f"{f} ({n:,})" for f, n, _ in rows],
        xlim=(0, 100),
        ylim=(4.85, -0.5),
        xlabel="Share of laureate–work associations (%)",
    )
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    ax.legend(
        handles=[
            Patch(color="#2f5f9e", label="Up to and including award year"),
            Patch(color="#e3a36f", label="After award year"),
        ],
        loc="lower center",
        bbox_to_anchor=(0.4, 1),
        ncol=2,
    )
    save(fig, "fig_timing")


def degree():
    c = {int(k): v for k, v in json.load(open("data/degree_counts.json")).items()}
    s = np.repeat(list(c), list(c.values()))
    n = len(s)
    fig, ax = plt.subplots(1, 2, figsize=(W, 2.6), gridspec_kw=dict(wspace=0.3))
    a, b = ax
    k = np.arange(1, 31)
    lam = np.log(1 + 1 / (s.mean() - 1))
    a.bar(k, [c.get(i, 0) for i in k], width=0.75, color="#9dc0e6", label="Laureates")
    a.plot(k, n * (1 - np.exp(-lam)) * np.exp(-lam * (k - 1)), color=INK, lw=1.2, ls="--", label="Exponential fit")
    a.set(ylim=(0, 150), xlabel="Number of laureate partners, $k$", ylabel="Number of laureates")
    a.legend(loc="upper right")
    tag(a, "a")
    u = np.unique(s)
    b.loglog(u, [(s >= v).mean() for v in u], "o", ms=3.8, color="#2f6fb3", mew=0, label="Laureates")
    x = np.linspace(1, 32, 300)
    b.plot(x, np.exp(-lam * (x - 1)), color=INK, lw=1.2, ls="--", label="Exponential fit")
    b.set(
        ylim=(8e-4, 1.5),
        xlabel="Number of laureate partners, $k$",
        ylabel="Fraction with at least $k$",
        xticks=[1, 2, 5, 10, 20, 30],
        xticklabels=[1, 2, 5, 10, 20, 30],
    )
    b.minorticks_off()
    b.legend(loc="lower left")
    tag(b, "b")
    save(fig, "fig_degree")


def breadth():
    fig, a = plt.subplots(figsize=(W * 0.8, 3.0))
    import pandas as pd

    M = pd.read_csv("data/laureate_measures.csv")
    for f in F:
        m = M.field == f
        a.scatter(M.partners[m], np.log10(M.shared_works[m]), s=8, color=C[f], alpha=0.6, lw=0)
    x = np.linspace(1, 28, 100)
    a.plot(x, np.log10(x), color="#888", lw=0.8, ls="--")
    for x, y, t in [
        (2.6, 2.81, "Akasaki, Amano"),
        (4.6, 2.66, "Mayor, Queloz"),
        (7.6, 2.5, "Brown, Goldstein"),
        (18.6, 2.45, "Acemoglu"),
        (26.8, 2.16, "Arrow"),
    ]:
        a.text(x, y, t, fontsize=7.4, va="center", ha="left" if t != "Arrow" else "center")
    a.legend(
        handles=[
            Line2D(
                [],
                [],
                marker="o",
                ls="",
                color=C[f],
                ms=3.6,
                label=f.replace("Physiology or ", "").replace("Economic Sciences", "Economics"),
            )
            for f in F
        ],
        loc="lower right",
        fontsize=7,
        labelspacing=0.2,
        handletextpad=0.1,
        bbox_to_anchor=(1.02, 0.0),
    )
    a.set(
        xlim=(0, 31),
        ylim=(-0.1, 2.95),
        yticks=[0, 1, 2],
        yticklabels=["1", "10", "100"],
        xlabel="Number of laureate partners, $k_i$",
        ylabel="Total shared works, $s_i$",
    )
    save(fig, "fig_breadth")


def clustering():
    import pandas as pd

    O = json.load(open("data/network_results.json"))
    M = pd.read_csv("data/laureate_measures.csv")
    fig, ax = plt.subplots(1, 2, figsize=(W, 2.5), gridspec_kw=dict(wspace=0.32))
    b, c = ax
    g = [(2, 2), (3, 3), (4, 5), (6, 8), (9, 12), (13, 29)]
    X = np.arange(6)
    S = M[M.partners > 1]
    for f in ("all",):
        y = [S.clustering[(S.partners >= l) & (S.partners <= h)] for l, h in g]
        b.errorbar(
            X,
            [v.mean() for v in y],
            [1.96 * v.std() / np.sqrt(len(v)) for v in y],
            fmt="o-",
            ms=4,
            color="#2f5f9e",
            lw=1.3,
            elinewidth=0.8,
            capsize=2,
        )
    b.set(
        xticks=X,
        xticklabels=["2", "3", "4–5", "6–8", "9–12", "13+"],
        ylim=(0, 0.56),
        xlabel="Number of partners",
        ylabel="Mean clustering coefficient",
    )
    b.grid(axis="y", color=GRID, lw=0.6)
    b.set_axisbelow(True)
    tag(b, "a")
    B = O["by_weight"]
    X = np.arange(4)
    c.bar(X - 0.19, [100 * q["cross"] for q in B], width=0.36, color="#b800b8", alpha=0.75, label="Ties across fields")
    c.bar(X + 0.19, [100 * q["overlap"] for q in B], width=0.36, color="#4a86c8", label="Shared partners")
    c.set(xticks=X, xticklabels=["1", "2–3", "4–10", ">10"], ylim=(0, 34), xlabel="Shared works per pair", ylabel="Percent")
    c.legend(loc="upper right", fontsize=8, handlelength=1, labelspacing=0.25)
    tag(c, "b")
    save(fig, "fig_clustering")


def centrality():
    import pandas as pd

    O = json.load(open("data/network_results.json"))
    M = pd.read_csv("data/laureate_measures.csv").dropna(subset=["betweenness"])
    fig, ax = plt.subplots(1, 3, figsize=(W, 2.45), gridspec_kw=dict(wspace=0.5, width_ratios=[1, 1, 1.05]))
    a, b, c = ax
    rng = np.random.default_rng(0)
    j = rng.uniform(-0.22, 0.22, len(M))
    for f in F:
        m = (M.field == f).values
        a.scatter((M.partners + j)[m], M.closeness[m], s=6, color=C[f], alpha=0.6, lw=0)
        b.scatter((M.partners + j)[m], M.eigenvector[m], s=6, color=C[f], alpha=0.6, lw=0)
    a.set(xlabel="Number of partners", ylabel="Closeness")
    b.set(xlabel="Number of partners", ylabel="Eigenvector centrality")
    a.text(25.4, 0.277, "Baltimore", fontsize=7, ha="right")
    a.text(26.6, 0.24, "Arrow", fontsize=7, ha="right")
    b.text(26, 0.985, "Arrow", fontsize=7, ha="right")
    b.text(25, 0.88, "Solow", fontsize=7, ha="right")
    b.text(26.4, 0.25, "Baltimore", fontsize=7, ha="right")
    a.set_ylim(0.06, 0.305)
    a.legend(
        handles=[
            Line2D(
                [],
                [],
                marker="o",
                ls="",
                color=C[f],
                ms=3.4,
                label=f.replace("Physiology or ", "").replace("Economic Sciences", "Economics"),
            )
            for f in F
        ],
        loc="lower right",
        fontsize=6.6,
        labelspacing=0.15,
        handletextpad=0,
        borderpad=0.1,
    )
    tag(a, "a")
    tag(b, "b")
    K = ["partners", "shared_works", "betweenness", "closeness", "eigenvector"]
    L = ["Partners", "Shared works", "Betweenness", "Closeness", "Eigenvector"]
    heat(c, [[O["spearman"][p][q] for q in K] for p in K], lambda v: f"{v:.2f}", seq, plt.Normalize(0, 1), L, L)
    for t in c.texts:
        t.set_fontsize(6.8)
    c.tick_params(labelsize=7)
    plt.setp(c.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")
    tag(c, "c", x=-0.3)
    save(fig, "fig_centrality")


def age():
    from scipy.optimize import curve_fit

    T = pd.read_csv("data/age_profile.csv")
    mean_age = 59.5  # mean age at the first award, all 757 laureates
    x = T.age_from.to_numpy() + 2.5
    total = T.mean_coauthored.to_numpy()

    def gauss(v, height, center, width):
        return height * np.exp(-((v - center) ** 2) / 2 / width**2)

    par = curve_fit(gauss, x, total, p0=[total.max(), 60, 20])[0]
    print("age: height, center and width of the Gaussian summary:", par.round(2))
    fig, a = plt.subplots(figsize=(W, 2.9))
    a.bar(x, total, width=4.2, color="#c3ccd4", label="Without another laureate")
    a.bar(x, T.mean_with_laureate, width=4.2, color="#123a6b", label="With another laureate")
    for i, j, m in zip(x, total, T.active_laureates):
        a.text(i, max(j, gauss(i, *par)) + 0.7, str(m), ha="center", fontsize=7.2, color=MUT)
    y = np.linspace(15, 100, 200)
    a.plot(y, gauss(y, *par), color="#c2622d", lw=1.4, label="Gaussian summary")
    a.axvline(mean_age, color="#444", lw=0.8, ls="--")
    a.text(mean_age + 0.7, 34, f"mean age at first award ({mean_age})", fontsize=7.8)
    a.set(
        ylim=(0, 36),
        xlim=(14, 101),
        xticks=x,
        xticklabels=[f"{v}–{v + 4}" for v in T.age_from],
        xlabel="Age at publication (years)",
        ylabel="Mean coauthored works\nper active laureate",
    )
    a.tick_params(axis="x", labelsize=7, rotation=45)
    a.legend(loc="upper left")
    save(fig, "fig_age")


def equal_earth(lon, lat):  # Savric, Patterson and Jenny (2019)
    A1, A2, A3, A4 = 1.340264, -0.081106, 0.000893, 0.003796
    t = np.arcsin(np.sqrt(3) / 2 * np.sin(np.radians(lat)))
    l = np.radians(lon)
    return (
        2 * np.sqrt(3) * l * np.cos(t) / (3 * (9 * A4 * t**8 + 7 * A3 * t**6 + 3 * A2 * t**2 + A1)),
        A4 * t**9 + A3 * t**7 + A2 * t**3 + A1 * t,
    )


def migration():
    import shapefile

    fig = plt.figure(figsize=(W + 0.5, 5.9))
    gs = fig.add_gridspec(2, 1, height_ratios=[2.25, 1], hspace=0.24)
    a = fig.add_subplot(gs[0])
    a.set_aspect("equal")
    a.axis("off")
    e = np.linspace(-90, 90, 181)
    X = np.r_[equal_earth(np.full(181, -180.0), e)[0], equal_earth(np.full(181, 180.0), e[::-1])[0]]
    Y = np.r_[equal_earth(np.full(181, -180.0), e)[1], equal_earth(np.full(181, 180.0), e[::-1])[1]]
    a.fill(X, Y, fc="#f3f7fa", ec="#9fb0bf", lw=0.8, zorder=0)
    for m in range(-150, 180, 30):
        a.plot(*equal_earth(np.full(181, float(m)), e), color="#dbe4ec", lw=0.4, zorder=0.5)
    for p in range(-60, 90, 30):
        a.plot(*equal_earth(np.linspace(-180, 180, 181), np.full(181, float(p))), color="#dbe4ec", lw=0.4, zorder=0.5)
    for sh in shapefile.Reader("data/land/naturalearth_lowres.shp").shapes():  # land only, no national borders
        parts = list(sh.parts) + [len(sh.points)]
        for i, j in zip(parts, parts[1:]):
            r = np.array(sh.points[i:j])
            r = np.vstack(
                [np.linspace(u, v, max(2, int(np.hypot(*(v - u)) // 2) + 1), endpoint=False) for u, v in zip(r[:-1], r[1:])]
                + [r[-1:]]
            )
            a.fill(*equal_earth(r[:, 0], r[:, 1]), fc="#d6dadd", ec="#d6dadd", lw=0.35, zorder=1)
    xm, ym = equal_earth(180.0, 0.0)[0], equal_earth(0.0, 90.0)[1]
    R = pd.read_csv("data/migration_routes.csv")
    P = pd.read_csv("data/country_points.csv").set_index("country")
    R["to_usa"] = R.country_award == "USA"
    place = {c: np.array(equal_earth(p.longitude, p.latitude), float) for c, p in P.iterrows()}
    for i, r in enumerate(R.sort_values(["to_usa", "laureates"], kind="stable").itertuples()):
        u, v = place[r.country_birth], place[r.country_award]
        if np.hypot(*(u - v)) < 0.01:  # same place under two names
            continue
        a.add_patch(
            FancyArrowPatch(
                u,
                v,
                connectionstyle=f"arc3,rad={0.16 + 0.025 * (i % 5)}",
                arrowstyle="-|>",
                mutation_scale=5.5,
                lw=0.35 + 0.26 * np.sqrt(r.laureates),
                color="#1a6df5" if r.to_usa else "#c03a55",
                alpha=0.6,
                shrinkA=0.5,
                shrinkB=1.5,
                zorder=3,
            )
        )
    for t, lo, la, ha in (
        ("USA", -104, 38, "center"),
        ("Canada", -106, 58, "center"),
        ("Japan", 146, 35.5, "left"),
        ("China", 101, 34, "center"),
        ("Australia", 134, -25, "center"),
        ("India", 78, 19, "center"),
    ):
        u, v = equal_earth(float(lo), float(la))
        a.text(u, v, t, fontsize=7.6, ha=ha, va="center", color="#222", zorder=5, fontweight="bold" if t == "USA" else "normal")
    a.set(xlim=(-xm * 1.01, xm * 1.01), ylim=(-ym * 1.01, ym * 1.01))
    a.legend(
        handles=[
            Line2D([], [], color="#1a6df5", lw=1.8, label=f"Moved to the USA ({R.laureates[R.to_usa].sum()})"),
            Line2D([], [], color="#c03a55", lw=1.8, label=f"Moved to another country ({R.laureates[~R.to_usa].sum()})"),
        ],
        loc="lower center",
        ncol=2,
        bbox_to_anchor=(0.5, -0.13),
    )
    tag(a, "a", x=0.03, y=0.95)
    b = fig.add_subplot(gs[1])
    R = R.head(8)
    b.barh(range(8), R.laureates, color="#1a6df5", height=0.68)
    for i, v in enumerate(R.laureates):
        b.text(v + 0.25, i, str(v), va="center")
    b.set(
        yticks=range(8),
        yticklabels=R.country_birth + " to " + R.country_award,
        ylim=(7.6, -0.6),
        xlim=(0, 22),
        xticks=[0, 5, 10, 15, 20],
        xlabel="Number of laureates",
    )
    b.tick_params(axis="y", length=0)
    b.grid(axis="x", color=GRID, lw=0.6)
    b.set_axisbelow(True)
    tag(b, "b", x=-0.18)
    save(fig, "fig_migration")


def education():
    T = pd.read_csv("data/education_top25.csv")
    short = {
        "Humboldt-Universität zu Berlin": "Humboldt University of Berlin",
        "Ludwig-Maximilians-Universität München": "LMU Munich",
    }
    N = T.institution.replace(short)
    E = T[F].to_numpy()
    fig, ax = plt.subplots(figsize=(W, 5.0))
    for i, r in enumerate(E):
        l = 0
        for f, v in zip(F, r):
            if v:
                ax.barh(i, v, left=l, color=C[f], height=0.74, edgecolor="w", lw=0.7)
            if v >= 3:
                ax.text(l + v / 2, i + 0.03, str(v), ha="center", va="center", fontsize=7, color="w")
            l += v
        ax.text(l + 0.8, i, str(l), va="center", fontsize=8, fontweight="bold")
    ax.set(yticks=range(25), yticklabels=N, ylim=(24.7, -0.7), xlim=(0, 80), xlabel="Laureates who studied at the institution")
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="x", color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    ax.legend(handles=[Patch(color=C[f], label=f) for f in F], loc="lower right")
    save(fig, "fig_education")


FIGURES = [
    ego,
    pipeline,
    isolation,
    degree,
    pairs,
    mixing,
    network,
    threshold,
    clustering,
    brokers,
    growth,
    timing,
    breadth,
    communities,
    centrality,
    age,
    education,
    migration,
]

if __name__ == "__main__":
    chosen = sys.argv[1:]
    for draw in FIGURES:
        if not chosen or draw.__name__ in chosen:
            draw()
