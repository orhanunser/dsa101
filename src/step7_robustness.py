"""Step 7 - Try to break the two main results.
(a) The flattening under other samples and other savings definitions. (b) Savings against salary.
Output: results/robustness.json"""
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import KFold

from common import B, RES, SEED, ci, fit_broken, load, save, spearman_boot
from step2_plateau import describe


def cv_r2(X, y, broken):
    """5-fold CV x 20. broken: break point from 41 quantiles (10th-90th) of the training fold, so that
    measures on different scales are treated the same way."""
    out = []
    for rep in range(20):
        p = np.empty(len(y))
        for tr, te in KFold(5, shuffle=True, random_state=rep).split(X):
            if broken:
                x = X[:, 0]
                _, c, b = fit_broken(x[tr], y[tr], np.quantile(x[tr], np.linspace(0.1, 0.9, 41)))
                p[te] = np.c_[np.ones(len(te)), x[te], np.maximum(x[te] - c, 0)] @ b
            else:
                p[te] = LinearRegression().fit(X[tr], y[tr]).predict(X[te])
        out.append(1 - ((y - p) ** 2).sum() / ((y - y.mean()) ** 2).sum())
    return np.array(out)


def main():
    cty, city = pd.read_csv(RES / "countries.csv"), pd.read_csv(RES / "cities.csv")
    y = cty.happiness.values
    flagged = [d["country"] for d in load("anomalies")["flagged"]]
    good = city[city.data_quality == 1].groupby("country")[["savings", "happiness"]].median()
    basket = city.assign(lean=city.net_salary - city.rent_1br_center - 0.5 * (city.total_cost - city.rent_1br_center),
                         outside=city.savings + city.rent_1br_center - city.rent_1br_outside
                         ).groupby("country")[["lean", "outside"]].median()
    variants = {
        "without the 7 anomalous countries": cty[~cty.country.isin(flagged)][["savings", "happiness"]],
        "without Lebanon": cty[cty.country != "Lebanon"][["savings", "happiness"]],
        "countries with 2+ cities": cty[cty.n_cities >= 2][["savings", "happiness"]],
        "high-quality price rows only": good,
        "savings = salary - rent": cty[["salary_minus_rent", "happiness"]],
        "half of the non-rent basket": pd.DataFrame({"s": basket.lean.values, "h": y}),
        "rent outside the centre": pd.DataFrame({"s": basket.outside.values, "h": y})}
    R = {"plateau": {}}
    for name, d in variants.items():
        a, b = d.iloc[:, 0].values.astype(float), d.iloc[:, 1].values.astype(float)
        R["plateau"][name], _ = describe(a, b, n_boot=1000)
        R["plateau"][name]["rho"] = round(spearmanr(a, b)[0], 2)

    s, w = cty.savings.values, cty.net_salary.values
    bs, bw = spearman_boot(s, y), spearman_boot(w, y)             # same seed = same resampled countries
    lw = np.log(w)
    cv = {"savings": cv_r2(s[:, None], y, True), "salary": cv_r2(w[:, None], y, True),
          "log_salary": cv_r2(lw[:, None], y, False), "log_salary_plus_savings": cv_r2(np.c_[lw, s], y, False)}
    R["salary"] = {
        "rho_savings": round(spearmanr(s, y)[0], 3), "rho_salary": round(spearmanr(w, y)[0], 3),
        "rho_savings_ci": ci(bs), "rho_salary_ci": ci(bw),
        "rho_diff": round(spearmanr(s, y)[0] - spearmanr(w, y)[0], 3), "rho_diff_ci": ci(bs - bw),
        "cv_r2": {k: {"R2": round(v.mean(), 3), "split_range": ci(v)} for k, v in cv.items()},
        "cv_diff_savings_minus_salary": {"diff": round((cv["savings"] - cv["salary"]).mean(), 3),
                                         "split_range": ci(cv["savings"] - cv["salary"])},
        "rho_between": round(spearmanr(s, w)[0], 2)}
    save("robustness", R)
    for k, v in R["plateau"].items():
        print(f"{k:36s}", v["n"], v["break"], v["slope_before"], v["slope_after"], v["slope_after_ci"],
              v["slope_change_ci"], v["break_test"])
    print(R["salary"])


if __name__ == "__main__":
    main()
