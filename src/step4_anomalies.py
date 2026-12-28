"""Step 4 - Countries far from the savings-happiness line, and the plateau without them.
Output: results/anomalies.json, results/country_residuals.csv"""
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

from common import RES, SEED, design, fit_broken, save

Z_CUT = 2.0
EAST_ASIA = ["South Korea", "Japan", "Hong Kong", "Singapore", "Taiwan", "China"]
LATIN_AMERICA = ["Mexico", "Guatemala", "Costa Rica", "Panama", "Dominican Republic", "Colombia", "Venezuela",
                 "Ecuador", "Peru", "Bolivia", "Chile", "Argentina", "Uruguay", "Paraguay", "Brazil", "El Salvador",
                 "Honduras", "Nicaragua", "Jamaica"]


def robust_z(r):
    """z-score from the median and the MAD, so extreme countries do not inflate the scale."""
    m = np.median(r)
    return (r - m) / (1.4826 * np.median(np.abs(r - m)))


def iso_score(X):
    X = StandardScaler().fit_transform(X)
    return np.mean([-IsolationForest(n_estimators=100, random_state=s).fit(X).score_samples(X)
                    for s in range(20)], axis=0)


def main():
    cty = pd.read_csv(RES / "countries.csv")[["country", "continent", "n_cities", "savings", "happiness"]]
    x, y, n = cty.savings.values, cty.happiness.values, len(cty)
    _, bp, beta = fit_broken(x, y)
    cty["expected"] = design(x, bp) @ beta
    res = np.empty(n)
    for i in range(n):                                   # leave-one-out: a country cannot pull its own line
        k = np.arange(n) != i
        _, c, b = fit_broken(x[k], y[k])
        res[i] = y[i] - (design(x[i:i + 1], c) @ b)[0]
    cty["residual"], cty["z"] = res, robust_z(res)

    rng, hits = np.random.default_rng(SEED), np.zeros(n)
    for _ in range(1000):
        i = rng.integers(0, n, n)
        _, c, b = fit_broken(x[i], y[i])
        hits += np.abs(robust_z(y - design(x, c) @ b)) >= Z_CUT
    cty["flag_rate"] = hits / 1000
    flagged = cty[cty.z.abs() >= Z_CUT].sort_values("z")

    cty["iso"] = iso_score(cty[["savings", "happiness"]])
    top_iso = set(cty.nlargest(len(flagged), "iso").country)
    cities = pd.read_csv(RES / "city_scores.csv")
    cities["iso"] = iso_score(cities[["pc1", "pc2", "qol", "savings"]])

    def region(names):
        g = cty[cty.country.isin(names)]
        return {"n": len(g), "below_line": int((g.z < 0).sum()), "above_line": int((g.z > 0).sum()),
                "mean_z": round(g.z.mean(), 2), "median_z": round(g.z.median(), 2)}

    R = {"z_cut": Z_CUT,
         "flagged": flagged[["country", "savings", "happiness", "expected", "z", "flag_rate"]].round(3).to_dict("records"),
         "flagged_above_break": int((flagged.savings > bp).sum()),
         "closest_rich": cty[cty.savings > bp].nsmallest(1, "z")[["country", "z"]].round(2).to_dict("records")[0],
         "isolation_forest_overlap": sorted(set(flagged.country) & top_iso),
         "unusual_cities": cities.nlargest(10, "iso").city.tolist(),
         "cutoffs": {str(t): {"flagged": int((cty.z.abs() >= t).sum()),
                              "rich": cty[(cty.savings > bp) & (cty.z.abs() >= t)].country.tolist()}
                     for t in [1.5, 2.0, 2.5, 3.0]},
         "east_asia": region(EAST_ASIA), "latin_america": region(LATIN_AMERICA)}
    cty.to_csv(RES / "country_residuals.csv", index=False)
    save("anomalies", R)
    print(flagged[["country", "savings", "z", "flag_rate"]].round(2).to_string(index=False))
    print({k: v for k, v in R.items() if k != "flagged"})


if __name__ == "__main__":
    main()
