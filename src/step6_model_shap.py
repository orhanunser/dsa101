"""Step 6 - Predict country happiness, then ask what the model relies on (SHAP), and what PCA adds (ablation).

Plan fixed before the first run: 5-fold CV x 20 repeats (seeds 0-19), same folds for every model; R2 is the main
metric and MAE the second; ridge vs boosting, SHAP on the better one; ablation = prices as PC1+PC2 / 29 raw
columns / none; checks = without anomalous countries, and city level with countries kept whole in the folds.
Changed or added later (marked "post-hoc" in the output): social support joined the inputs after a first run
without it; the log-salary baseline, the country bootstrap and the variants without social support.
Output: results/model.json, results/shap_values.csv"""
import itertools
import math

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin, clone
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.linear_model import LinearRegression, RidgeCV
from sklearn.model_selection import GroupKFold, KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from common import B, PLATEAU_CUT, RES, SEED, ci, design, fit_broken, load, save
from step1_build_data import PCA_COLS

REPEATS, FOLDS = 20, 5
QOL4 = ["ua_safety", "ua_healthcare", "ua_tolerance", "ua_environment"]
FEATURES = ["savings", "pc1", "pc2", *QOL4, "social_support"]
GROUPS = {"social support": ["social_support"], "quality of life": QOL4, "money": ["savings"], "prices": ["pc1", "pc2"]}


class BrokenLine(BaseEstimator, RegressorMixin):
    """Money-only model; the break point is chosen inside each training fold."""
    def fit(self, X, y):
        _, self.c_, self.beta_ = fit_broken(X[:, 0], y)
        return self

    def predict(self, X):
        return design(X[:, 0], self.c_) @ self.beta_


def ridge():
    return make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-2, 3, 30)))


def boosting():
    return GradientBoostingRegressor(n_estimators=300, max_depth=2, learning_rate=0.03, subsample=0.8,
                                     min_samples_leaf=4, random_state=0)


def cv_predictions(model, X, y, groups=None):
    """Out-of-fold predictions, one row per repeat. Every value is predicted by a model that never saw it."""
    out = np.empty((REPEATS, len(y)))
    for rep in range(REPEATS):
        if groups is None:
            splits = KFold(FOLDS, shuffle=True, random_state=rep).split(X)
        else:
            code = pd.Categorical(groups).codes
            perm = np.random.default_rng(rep).permutation(code.max() + 1)
            splits = GroupKFold(FOLDS).split(X, y, perm[code])
        for tr, te in splits:
            if model is None:
                out[rep, te] = y[tr].mean()
                continue
            m = clone(model)
            if "random_state" in m.get_params():
                m.set_params(random_state=rep)
            out[rep, te] = m.fit(X[tr], y[tr]).predict(X[te])
    return out


def r2(pred, y):
    return 1 - ((y - pred) ** 2).sum(-1) / ((y - y.mean(-1, keepdims=True)) ** 2).sum(-1)


def r2_boot(pred, y, seed=SEED):
    """Uncertainty from both sources: a random CV repeat and a resample of the countries."""
    rng = np.random.default_rng(seed)
    rep, i = rng.integers(0, len(pred), B), rng.integers(0, len(y), (B, len(y)))
    return r2(pred[rep[:, None], i], y[i])


def score(pred, y):
    r = r2(pred, y)
    return {"R2": round(r.mean(), 3), "R2_ci": ci(r2_boot(pred, y)), "R2_split_range": ci(r),
            "MAE": round(np.abs(y - pred).mean(), 3)}


def exact_shap(model, X):
    """Exact interventional Shapley values: all 2^p feature subsets, background = all countries."""
    n, p = X.shape
    V = {}
    for k in range(p + 1):
        for S in itertools.combinations(range(p), k):
            Xb = np.repeat(X[None], n, axis=0)
            Xb[:, :, list(S)] = X[:, None, list(S)]
            V[S] = model.predict(Xb.reshape(-1, p)).reshape(n, n).mean(1)
    phi = np.zeros((n, p))
    for j in range(p):
        rest = [f for f in range(p) if f != j]
        for k in range(p):
            w = math.factorial(k) * math.factorial(p - k - 1) / math.factorial(p)
            for S in itertools.combinations(rest, k):
                phi[:, j] += w * (V[tuple(sorted(S + (j,)))] - V[S])
    assert np.allclose(phi.sum(1) + V[()], model.predict(X))      # contributions add up to the prediction
    return phi, float(V[()].mean())


def ridge_shap(model, X):
    """For a linear model the exact Shapley value is coefficient x (value - mean)."""
    b = model[-1].coef_ / model[0].scale_
    return b * (X - X.mean(0))


def shares(phi, mask):
    v = {g: np.abs(phi[mask][:, [FEATURES.index(f) for f in fs]].sum(1)).mean() for g, fs in GROUPS.items()}
    return {g: v[g] / sum(v.values()) for g in v}


def main():
    cities = pd.read_csv(RES / "cities.csv").merge(
        pd.read_csv(RES / "city_scores.csv")[["city", "country", "pc1", "pc2"]], on=["city", "country"])
    num = list(dict.fromkeys([*FEATURES, *PCA_COLS, "happiness"]))
    cty = cities.groupby("country")[num].median()
    X, y = cty[FEATURES].values, cty.happiness.values
    logw, raw = np.log(cty[["net_salary"]].values), np.log1p(cty[PCA_COLS].values)
    no_price = [f for f in FEATURES if f not in ("pc1", "pc2")]
    no_ss = [f for f in FEATURES if f != "social_support"]
    R = {"n": len(y), "features": FEATURES}

    P = {"mean": cv_predictions(None, X, y), "savings": cv_predictions(BrokenLine(), X[:, :1], y),
         "ridge": cv_predictions(ridge(), X, y), "boosting": cv_predictions(boosting(), X, y),
         "raw_prices": cv_predictions(ridge(), np.c_[cty[no_price].values, raw], y),
         "no_prices": cv_predictions(ridge(), cty[no_price].values, y),
         # post-hoc
         "log_salary": cv_predictions(LinearRegression(), logw, y),
         "no_social": cv_predictions(ridge(), cty[no_ss].values, y),
         "social_only": cv_predictions(LinearRegression(), cty[["social_support"]].values, y),
         "salary_plus_social": cv_predictions(LinearRegression(), np.c_[logw, cty.social_support.values], y)}
    R["cv"] = {k: score(v, y) for k, v in P.items()}

    def gain(a, b):
        d = r2_boot(P[a], y) - r2_boot(P[b], y)                   # same countries and repeats in both
        return {"gain": round((r2(P[a], y) - r2(P[b], y)).mean(), 3), "ci": ci(d)}

    R["gains"] = {f"{a} - {b}": gain(a, b) for a, b in [
        ("ridge", "savings"), ("ridge", "log_salary"), ("ridge", "boosting"), ("ridge", "raw_prices"),
        ("ridge", "no_prices"), ("ridge", "no_social"), ("no_social", "savings"), ("no_social", "log_salary"),
        ("salary_plus_social", "log_salary")]}

    best = max(["ridge", "boosting"], key=lambda k: R["cv"][k]["R2"])
    assert best == "ridge"
    m = ridge().fit(X, y)
    phi, base = exact_shap(m, X)
    assert np.allclose(phi, ridge_shap(m, X))                      # two independent computations agree
    everyone, high = np.ones(len(y), bool), cty.savings.values > PLATEAU_CUT
    rng, S_all, S_high = np.random.default_rng(SEED), [], []
    for _ in range(B):                                             # refit on resampled countries
        i = rng.integers(0, len(y), len(y))
        f = ridge_shap(ridge().fit(X[i], y[i]), X[i])
        S_all.append(list(shares(f, everyone[i]).values()))
        S_high.append(list(shares(f, high[i]).values()))
    R["shap"] = {"base": round(base, 3), "ridge_alpha": round(float(m[-1].alpha_), 2),
                 "per_feature": {f: round(float(np.abs(phi[:, j]).mean()), 3) for j, f in enumerate(FEATURES)},
                 "all": {}, "high": {}}
    for name, mask, S in [("all", everyone, np.array(S_all)), ("high", high, np.array(S_high))]:
        sh = shares(phi, mask)
        R["shap"][name] = {g: {"share": round(sh[g], 3), "ci": ci(S[:, j])} for j, g in enumerate(GROUPS)}
        R["shap"][name + "_social_first"] = round(float((S.argmax(1) == 0).mean()), 3)
    pd.DataFrame(phi, columns=FEATURES, index=cty.index).round(4).to_csv(RES / "shap_values.csv")

    keep = ~cty.index.isin([d["country"] for d in load("anomalies")["flagged"]])
    cy, g = cities.happiness.values, cities.country.values
    R["robustness"] = {
        "savings, 80 countries": score(cv_predictions(BrokenLine(), X[keep, :1], y[keep]), y[keep]),
        "ridge, 80 countries": score(cv_predictions(ridge(), X[keep], y[keep]), y[keep])}
    for k, mod, XX in [("savings", BrokenLine(), cities[["savings"]].values), ("ridge", ridge(), cities[FEATURES].values)]:
        pred = cv_predictions(mod, XX, cy, g)
        r, rng = r2(pred, cy), np.random.default_rng(SEED)
        rows, boot = [np.flatnonzero(g == c) for c in np.unique(g)], []
        for _ in range(B):                                         # resample whole countries
            i = np.concatenate([rows[j] for j in rng.integers(0, len(rows), len(rows))])
            boot.append(r2(pred[rng.integers(0, REPEATS), i], cy[i]))
        R["robustness"][f"{k}, 242 cities"] = {"R2": round(r.mean(), 3), "R2_ci": ci(boot), "R2_split_range": ci(r)}
    save("model", R)
    for k, v in R["cv"].items():
        print(f"{k:20s}", v)
    print(R["gains"], R["shap"], R["robustness"], sep="\n")


if __name__ == "__main__":
    main()
