"""Step 5 - Which factors move with happiness, before and after money is held fixed? (87 countries)
Planned: savings and social support. All other factors, the split and the partial correlations are exploratory.
Output: results/correlations.json, results/correlations.csv, results/partial.csv"""
import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr, t as t_dist

from common import PLATEAU_CUT, RES, SEED, B, ci, holm, load, partial_spearman, save, spearman_boot

FACTORS = {
    "savings": ("Monthly savings", "money"), "net_salary": ("Net salary", "money"), "gdp": ("GDP per capita", "money"),
    "pc1": ("Price level (PC1)", "prices"), "total_cost": ("Cost of living", "prices"),
    "rent_to_salary": ("Rent / salary", "prices"), "ua_housing_affordability": ("Housing affordability", "prices"),
    "ua_environment": ("Environmental quality", "quality of life"), "ua_healthcare": ("Healthcare", "quality of life"),
    "ua_education": ("Education", "quality of life"), "ua_business_freedom": ("Business freedom", "quality of life"),
    "ua_internet": ("Internet access", "quality of life"), "ua_tolerance": ("Tolerance", "quality of life"),
    "ua_commute": ("Commute", "quality of life"), "ua_economy": ("Economy", "quality of life"),
    "ua_safety": ("Safety", "quality of life"), "ua_startups": ("Startups", "quality of life"),
    "ua_outdoors": ("Outdoors", "quality of life"), "ua_leisure_culture": ("Leisure and culture", "quality of life"),
    "ua_tax_friendliness": ("Tax friendliness", "quality of life"),
    "social_support": ("Social support", "WHR items"), "healthy_life": ("Healthy life expectancy", "WHR items"),
    "low_corruption": ("Low corruption", "WHR items"), "freedom": ("Freedom to choose", "WHR items"),
    "generosity": ("Generosity", "WHR items")}
COLS = list(FACTORS)


def partial_table(ctry, control):
    h, z, n = ctry.happiness.values, ctry[control].values, len(ctry)
    i = np.random.default_rng(SEED).integers(0, n, (B, n))
    rows = []
    for c in [c for c in COLS if c != control]:
        x = ctry[c].values
        r = float(partial_spearman(x, h, z)[0])
        p = 2 * t_dist.sf(abs(r) * np.sqrt((n - 3) / (1 - r ** 2)), n - 3)
        lo, hi = ci(partial_spearman(x[i], h[i], z[i]))
        rows.append({"factor": c, "label": FACTORS[c][0], "group": FACTORS[c][1], "rho": r, "ci_low": lo,
                     "ci_high": hi, "p": p})
    t = pd.DataFrame(rows)
    t["p_holm"] = holm(t.p)
    t["linked"] = (t.p_holm < 0.05) & (t.ci_low * t.ci_high > 0)
    return t


def main():
    cities = pd.read_csv(RES / "cities.csv").merge(
        pd.read_csv(RES / "city_scores.csv")[["city", "country", "pc1"]], on=["city", "country"])

    def countries(agg="median", min_cities=1, drop=()):
        g = cities[~cities.country.isin(drop)]
        g = g[g.groupby("country").city.transform("size") >= min_cities]
        return g.groupby("country")[[*COLS, "happiness"]].agg(agg)

    ctry, R = countries(), {}
    rows = []
    for c in COLS:
        r, p = spearmanr(ctry[c], ctry.happiness)
        lo, hi = ci(spearman_boot(ctry[c], ctry.happiness))
        rows.append({"factor": c, "label": FACTORS[c][0], "group": FACTORS[c][1], "rho": r, "ci_low": lo,
                     "ci_high": hi, "p": p})
    raw = pd.DataFrame(rows)
    raw["p_holm"] = holm(raw.p)
    raw = raw.sort_values("rho", ascending=False)
    raw.to_csv(RES / "correlations.csv", index=False)
    R["raw"] = raw.set_index("factor").to_dict("index")
    R["not_linked"] = raw[raw.p_holm >= 0.05].label.tolist()

    p1, p2 = partial_table(ctry, "savings"), partial_table(ctry, "net_salary")
    part = p1.merge(p2[["factor", "rho", "ci_low", "ci_high", "p_holm", "linked"]], on="factor", how="left",
                    suffixes=("", "_salary")).sort_values("rho", ascending=False)
    part.to_csv(RES / "partial.csv", index=False)
    R["partial"] = part.set_index("factor").to_dict("index")
    both = part[part.linked & (part.linked_salary == True) & (part.rho > 0)]        # noqa: E712
    R["linked_after_money"] = both.factor.tolist()

    # Is the savings-happiness link weaker in the high-savings group? Bootstrap of the difference
    lo_, hi_ = ctry[ctry.savings <= PLATEAU_CUT], ctry[ctry.savings > PLATEAU_CUT]
    R["split"] = {"n_low": len(lo_), "n_high": len(hi_)}
    for c in ["savings", "social_support", "freedom"]:
        a, b = spearman_boot(lo_[c], lo_.happiness, seed=1), spearman_boot(hi_[c], hi_.happiness, seed=2)
        r1, r2 = spearmanr(lo_[c], lo_.happiness)[0], spearmanr(hi_[c], hi_.happiness)[0]
        R["split"][c] = {"low": round(r1, 3), "low_ci": ci(a), "high": round(r2, 3), "high_ci": ci(b),
                         "diff": round(r2 - r1, 3), "diff_ci": ci(b - a)}

    anomalies = [d["country"] for d in load("anomalies")["flagged"]]
    base = ctry[COLS].corrwith(ctry.happiness, method="spearman")
    strong, R["robustness"] = base[base.abs() >= 0.3].index, []
    for name, kw, method in [("Pearson correlation", {}, "pearson"),
                             ("without 7 anomalous countries", {"drop": anomalies}, "spearman"),
                             ("countries with 2+ cities", {"min_cities": 2}, "spearman"),
                             ("mean of cities", {"agg": "mean"}, "spearman")]:
        t = countries(**kw)
        r = t[COLS].corrwith(t.happiness, method=method)
        R["robustness"].append({"variant": name, "n": len(t), "rank_agreement": round(spearmanr(r, base)[0], 2),
                                "sign_flips": int((np.sign(r[strong]) != np.sign(base[strong])).sum()),
                                "savings": round(r["savings"], 2), "social_support": round(r["social_support"], 2)})
    save("correlations", R)
    print(raw[["label", "rho", "ci_low", "ci_high", "p_holm"]].round(3).head(8).to_string(index=False))
    print("after money:", R["linked_after_money"], "\n", R["split"], "\n", R["robustness"])


if __name__ == "__main__":
    main()
