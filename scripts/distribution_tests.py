"""Distribution fits (Table 3). Reads data/degree_counts.json, data/pair_weights.json; writes data/distribution_results.json.
Every goodness-of-fit p-value is a parametric bootstrap: NSIM samples of the observed size are drawn from the fitted model,
the parameters (and the cutoff, where it is estimated) are re-estimated in each sample, and p is the share of samples whose
Kolmogorov-Smirnov distance is at least the observed one."""

import json, os, numpy as np
from scipy import stats
from scipy.special import zeta, ndtr
from scipy.optimize import minimize, minimize_scalar

NSIM = int(os.environ.get("NSIM", 10000))
NBOOT = 2000
rng = np.random.default_rng(20261225)
c = {int(k): v for k, v in json.load(open("data/degree_counts.json")).items()}
deg = np.repeat(list(c), list(c.values())).astype(float)
wt = np.array(json.load(open("data/pair_weights.json")), float)
K = np.arange(1, 3001.0)
lK = np.log(K)


def uc(t):
    u, n = np.unique(t, return_counts=True)
    return u, n.astype(float)


# --- power law: the estimate depends on the data only through the mean logarithm, so invert once on a grid
AG = np.linspace(1.05, 12, 6000)
TAB = {}


def alpha(ml, xm):
    if xm not in TAB:
        h = 1e-5
        TAB[xm] = -(np.log(zeta(AG + h, xm)) - np.log(zeta(AG - h, xm))) / (2 * h)
    return np.interp(-ml, -TAB[xm], AG)


def ks(u, n, sf):  # sf(x)=P(X>=x); the largest gap lies at an observed value or just before the next one
    N = n.sum()
    up = 1 - np.cumsum(n) / N
    a = abs(up - sf(u + 1)).max()
    b = abs((np.r_[N, N - np.cumsum(n)[:-1]]) / N - sf(u)).max()
    return max(a, b)


class PL:
    k = 1

    @staticmethod
    def fit(u, n, x0=None):
        return (float(alpha((n * np.log(u)).sum() / n.sum(), 1)),)

    @staticmethod
    def ll(u, p):
        return -p[0] * np.log(u) - np.log(zeta(p[0], 1))

    @staticmethod
    def sf(p):
        z = zeta(p[0], 1)
        return lambda x: zeta(p[0], x) / z

    @staticmethod
    def rvs(p, m):
        g = np.arange(1, 200001.0)
        S = np.cumsum(g ** -p[0]) / zeta(p[0], 1)
        return np.minimum(np.searchsorted(S, rng.random(m)) + 1, 200000).astype(float)


class EXP:
    k = 1

    @staticmethod
    def fit(u, n, x0=None):
        return (float(np.log(1 + 1 / ((n * u).sum() / n.sum() - 1))),)

    @staticmethod
    def ll(u, p):
        return np.log(-np.expm1(-p[0])) - p[0] * (u - 1)

    @staticmethod
    def sf(p):
        return lambda x: np.exp(-p[0] * (x - 1))

    @staticmethod
    def rvs(p, m):
        return rng.geometric(-np.expm1(-p[0]), m).astype(float)


class LN:  # lognormal rounded to integers, conditional on x>=1: P(x) proportional to Phi(ln(x+1/2))-Phi(ln(x-1/2))
    k = 2

    @staticmethod
    def sf(p):
        z = ndtr(-(np.log(0.5) - p[0]) / p[1])
        return lambda x: ndtr(-(np.log(np.asarray(x) - 0.5) - p[0]) / p[1]) / z

    @staticmethod
    def ll(u, p):
        f = LN.sf(p)
        return np.log(np.maximum(f(u) - f(u + 1), 1e-300))

    @staticmethod
    def fit(u, n, x0=None):
        f = lambda q: -(n * LN.ll(u, (q[0], np.exp(q[1])))).sum()
        S = [(x0[0], np.log(x0[1]))] if x0 else [(1, 0), (0, 0.4), (-2, 0.8), (-5, 1)]
        q = min(
            (minimize(f, s, method="Nelder-Mead", options=dict(xatol=1e-3, fatol=1e-3, maxiter=2000)) for s in S),
            key=lambda z: z.fun,
        ).x
        return (float(q[0]), float(np.exp(q[1])))

    @staticmethod
    def rvs(p, m):
        lo = ndtr((np.log(0.5) - p[0]) / p[1])
        from scipy.special import ndtri

        return np.maximum(np.round(np.exp(p[0] + p[1] * ndtri(lo + (1 - lo) * rng.random(m)))), 1)


class CUT:  # power law with exponential cutoff
    k = 2

    @staticmethod
    def pmf(p):
        q = -p[0] * lK - p[1] * K
        q = np.exp(q - q.max())
        return q / q.sum()

    @staticmethod
    def sf(p):
        S = np.r_[1 - np.r_[0, np.cumsum(CUT.pmf(p))], 0]
        return lambda x: np.maximum(S[np.minimum(np.asarray(x).astype(int) - 1, len(S) - 1)], 0)

    @staticmethod
    def ll(u, p):
        q = -p[0] * lK - p[1] * K
        m = q.max()
        return -p[0] * np.log(u) - p[1] * u - m - np.log(np.exp(q - m).sum())

    @staticmethod
    def fit(u, n, x0=None):
        a, b, N = (n * np.log(u)).sum(), (n * u).sum(), n.sum()

        def f(q):
            l = np.exp(q[1])
            v = -q[0] * lK - l * K
            m = v.max()
            return N * (m + np.log(np.exp(v - m).sum())) + q[0] * a + l * b

        S = [(x0[0], np.log(x0[1]))] if x0 else [(0, -1), (1.8, -7), (1, -3)]
        q = min(
            (minimize(f, s, method="Nelder-Mead", options=dict(xatol=1e-3, fatol=1e-3, maxiter=2000)) for s in S),
            key=lambda z: z.fun,
        ).x
        return (float(q[0]), float(np.exp(q[1])))

    @staticmethod
    def rvs(p, m):
        return rng.choice(K, m, p=CUT.pmf(p))


MD = dict(power_law=PL, exponential=EXP, lognormal=LN, cutoff=CUT)
OUT = {}
for lab, x in (("partners", deg), ("works", wt)):
    u, n = uc(x)
    N = len(x)
    R = {}
    LL = {}
    for m, c in MD.items():
        p = c.fit(u, n)
        D = ks(u, n, c.sf(p))
        l = c.ll(u, p)
        LL[m] = l
        T = (n * l).sum()
        ge = 0
        for _ in range(NSIM):
            v, q = uc(c.rvs(p, N))
            ge += ks(v, q, c.sf(c.fit(v, q, p))) >= D
        B = np.array([c.fit(*uc(rng.choice(x, N)), p) for _ in range(NBOOT)])
        pv = ge / NSIM
        R[m] = dict(
            par=p,
            se=B.std(0).tolist(),
            ci=np.percentile(B, [2.5, 97.5], axis=0).T.tolist(),
            D=float(D),
            p=pv,
            p_mc=float(np.sqrt(pv * (1 - pv) / NSIM)),
            loglik=float(T),
            aic=float(2 * c.k - 2 * T),
        )
        print(lab, m, R[m], flush=True)
    a0 = min(r["aic"] for r in R.values())
    for m in R:
        R[m]["daic"] = R[m]["aic"] - a0
        if m != "power_law":
            d = np.repeat(LL["power_law"] - LL[m], n.astype(int))
            LR = d.sum()
            R[m]["LR"] = float(LR)
            R[m]["LR_p"] = (
                float(2 * stats.norm.sf(abs(LR) / (np.sqrt(N) * d.std())))
                if m != "cutoff"
                else float(stats.chi2.sf(max(-2 * LR, 0), 1))
            )

    # tail of a power law with estimated cutoff
    def scan(v, q, minn=30):
        best = None
        for xm in range(1, (13 if lab == "partners" else 31)):
            t = v >= xm
            nt = q[t].sum()
            if nt < minn:
                break
            a = alpha((q[t] * np.log(v[t])).sum() / nt, xm)
            z = zeta(a, xm)
            D = ks(v[t], q[t], lambda y: zeta(a, y) / z)
            if best is None or D < best[0]:
                best = (float(D), xm, float(a), int(nt))
        return best

    D, xm, a, nt = scan(u, n)
    body = x[x < xm]
    g = np.arange(xm, 200001.0)
    S = np.cumsum(g**-a) / zeta(a, xm)
    ge = 0
    for _ in range(NSIM):
        m = rng.binomial(N, nt / N)
        y = np.minimum(np.searchsorted(S, rng.random(m)), len(g) - 1) + xm
        y = np.r_[rng.choice(body, N - m) if len(body) else [], y]
        ge += scan(*uc(y))[0] >= D
    R["tail"] = dict(D=D, xmin=xm, alpha=a, n=nt, p=ge / NSIM)
    t = x[x >= xm]
    if xm > 1:
        lam = np.log(1 + 1 / (t.mean() - xm))
        d = (-a * np.log(t) - np.log(zeta(a, xm))) - (np.log(-np.expm1(-lam)) - lam * (t - xm))
        R["tail"].update(LR_exp=float(d.sum()), LR_exp_p=float(2 * stats.norm.sf(abs(d.sum()) / (np.sqrt(len(t)) * d.std()))))
    R["alpha_by_cutoff"] = {q: float(alpha(np.log(x[x >= q]).mean(), q)) for q in (1, 2, 3, 5, 10, 20) if (x >= q).sum() > 30}
    s = np.sort(x)
    R["gini"] = float(2 * (np.arange(1, N + 1) @ s) / (N * s.sum()) - (N + 1) / N)
    OUT[lab] = R
    print(lab, R["tail"], R["alpha_by_cutoff"], R["gini"], flush=True)
OUT["works"]["expected"] = {
    str(q): [
        float(len(wt) * zeta(OUT["works"]["power_law"]["par"][0], q) / zeta(OUT["works"]["power_law"]["par"][0], 1)),
        int((wt >= q).sum()),
    ]
    for q in (10, 50, 100, 200, 400)
}
OUT["partners"]["expected_one"] = float(len(deg) / zeta(OUT["partners"]["power_law"]["par"][0], 1))
sw = np.array(json.load(open("data/strength.json")), float)
s = np.sort(sw)
N = len(s)
OUT["gini_strength"] = float(2 * (np.arange(1, N + 1) @ s) / (N * s.sum()) - (N + 1) / N)
json.dump(OUT, open("data/distribution_results.json", "w"), indent=1)
print(OUT["works"]["expected"], OUT["partners"]["expected_one"], OUT["gini_strength"])
