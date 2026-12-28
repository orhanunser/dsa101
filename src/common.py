"""Shared settings and statistics used by every step."""
import json
from pathlib import Path

import numpy as np
from scipy.stats import rankdata

ROOT = Path(__file__).resolve().parents[1]
RAW, RES, FIG = ROOT / "data" / "raw", ROOT / "results", ROOT / "figures"
RES.mkdir(exist_ok=True)
FIG.mkdir(exist_ok=True)

SEED = 0
B = 2000                                  # bootstrap resamples
GRID = np.arange(0, 2501, 50.0)           # candidate break points, USD per month
PLATEAU_CUT = 1000                        # "high-savings" group: median savings above this
NAVY, ORANGE, GREY = "#1D3557", "#D95F1E", "#9AA7B5"


def save(name, obj):
    (RES / f"{name}.json").write_text(json.dumps(obj, indent=1, ensure_ascii=False, default=float), encoding="utf-8")


def load(name):
    return json.loads((RES / f"{name}.json").read_text(encoding="utf-8"))


def ci(a, digits=3):
    """95% percentile interval."""
    return [round(float(v), digits) for v in np.nanpercentile(a, [2.5, 97.5])]


# ---------------------------------------------------------------- broken line
def design(x, b):
    return np.c_[np.ones_like(x), x, np.maximum(x - b, 0)]


def fit_line(x, y):
    X = np.c_[np.ones_like(x), x]
    beta = np.linalg.lstsq(X, y, rcond=None)[0]
    return float(((y - X @ beta) ** 2).sum()), beta


def fit_broken(x, y, grid=GRID):
    """y = b0 + b1*x + b2*max(x - c, 0); c is chosen on the grid by least squares."""
    best = None
    for c in grid:
        X = design(x, c)
        beta = np.linalg.lstsq(X, y, rcond=None)[0]
        sse = float(((y - X @ beta) ** 2).sum())
        if best is None or sse < best[0]:
            best = (sse, float(c), beta)
    return best


def slopes(beta):
    """Slope before, slope after, change; points per +$1,000."""
    return beta[1] * 1000, (beta[1] + beta[2]) * 1000, beta[2] * 1000


def sup_f(x, y):
    """Largest F statistic for adding a break, over all candidate break points."""
    s0 = fit_line(x, y)[0]
    s1 = fit_broken(x, y)[0]
    return (s0 - s1) / (s1 / (len(x) - 4))


def break_test(x, y, n_boot=B, seed=SEED):
    """Does a break fit better than one straight line? The break point is re-selected in every
    simulated data set, so the p-value accounts for the search. Wild (sign-flip) bootstrap under H0."""
    rng = np.random.default_rng(seed)
    beta = fit_line(x, y)[1]
    fitted = beta[0] + beta[1] * x
    e, f_obs = y - fitted, sup_f(x, y)
    sims = [sup_f(x, fitted + e * rng.choice([-1.0, 1.0], len(x))) for _ in range(n_boot)]
    return {"supF": round(f_obs, 2), "p": round((1 + sum(s >= f_obs for s in sims)) / (n_boot + 1), 4)}


def broken_boot(x, y, groups=None, n_boot=B, seed=SEED):
    """Bootstrap the whole procedure (break point re-estimated each time).
    groups: resample whole groups, e.g. countries, instead of single rows."""
    rng = np.random.default_rng(seed)
    if groups is not None:
        idx = [np.flatnonzero(groups == g) for g in np.unique(groups)]
    out = []
    for _ in range(n_boot):
        if groups is None:
            i = rng.integers(0, len(x), len(x))
        else:
            i = np.concatenate([idx[j] for j in rng.integers(0, len(idx), len(idx))])
        _, c, beta = fit_broken(x[i], y[i])
        out.append((c, *slopes(beta), *beta))
    return np.array(out)


# ---------------------------------------------------------------- rank correlation
def _rowcorr(a, b):
    a, b = a - a.mean(1, keepdims=True), b - b.mean(1, keepdims=True)
    with np.errstate(invalid="ignore", divide="ignore"):
        return (a * b).sum(1) / np.sqrt((a ** 2).sum(1) * (b ** 2).sum(1))


def spearman_boot(x, y, n_boot=B, seed=SEED):
    x, y = np.asarray(x, float), np.asarray(y, float)
    i = np.random.default_rng(seed).integers(0, len(x), (n_boot, len(x)))
    return _rowcorr(rankdata(x[i], axis=1), rankdata(y[i], axis=1))


def _resid(v, z):
    vc, zc = v - v.mean(1, keepdims=True), z - z.mean(1, keepdims=True)
    return vc - (vc * zc).sum(1, keepdims=True) / (zc ** 2).sum(1, keepdims=True) * zc


def partial_spearman(x, y, z):
    """Rank correlation of x and y after removing the (rank-)linear effect of z. Rows = samples."""
    x, y, z = (rankdata(np.atleast_2d(np.asarray(v, float)), axis=1) for v in (x, y, z))
    return _rowcorr(_resid(x, z), _resid(y, z))


def holm(p):
    p = np.asarray(p, float)
    o, k = p.argsort(), len(p)
    out = np.empty(k)
    out[o] = np.minimum(1, np.maximum.accumulate((k - np.arange(k)) * p[o]))
    return out


def plot_style():
    import matplotlib
    import matplotlib.pyplot as plt
    matplotlib.rcParams.update({
        "font.family": "serif", "font.serif": ["Times New Roman", "Liberation Serif", "DejaVu Serif"],
        "mathtext.fontset": "stix", "font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 7.5,
        "ytick.labelsize": 7.5, "legend.fontsize": 7, "axes.spines.top": False, "axes.spines.right": False,
        "axes.linewidth": 0.6, "savefig.dpi": 600, "figure.dpi": 150})
    return plt
