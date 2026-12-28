"""Step 2 - Main result: does happiness flatten as monthly savings rise?
Unit: 87 countries. Output: results/plateau.json, results/plateau_boot.csv"""
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from common import (B, PLATEAU_CUT, RES, SEED, break_test, broken_boot, ci, fit_broken, fit_line, save, slopes,
                    spearman_boot)


def describe(x, y, groups=None, test=True, n_boot=B):
    """Break point, slopes and intervals; every interval re-estimates the break point."""
    _, c, beta = fit_broken(x, y)
    s1, s2, d = slopes(beta)
    bt = broken_boot(x, y, groups, n_boot)
    out = {"n": len(x), "break": c, "break_ci": ci(bt[:, 0], 0),
           "slope_before": round(s1, 3), "slope_before_ci": ci(bt[:, 1]),
           "slope_after": round(s2, 3), "slope_after_ci": ci(bt[:, 2]),
           "slope_change": round(d, 3), "slope_change_ci": ci(bt[:, 3]),
           "share_boot_flatter": round(float((bt[:, 3] < 0).mean()), 3)}
    if test:
        out["break_test"] = break_test(x, y)
    return out, bt


def curve_table(x, w, y):
    """In-sample comparison of simple shapes. Lower BIC is better."""
    n, o = len(y), np.ones(len(y))
    sst = ((y - y.mean()) ** 2).sum()
    rows = []
    for name, X in [("savings, straight line", np.c_[o, x]), ("savings, quadratic", np.c_[o, x / 1000, (x / 1000) ** 2]),
                    ("log net salary, straight line", np.c_[o, np.log(w)])]:
        beta = np.linalg.lstsq(X, y, rcond=None)[0]
        rows.append((name, ((y - X @ beta) ** 2).sum(), X.shape[1]))
    rows.insert(1, ("savings, broken line", fit_broken(x, y)[0], 4))       # break point counts as a parameter
    return [{"shape": a, "R2": round(1 - s / sst, 3), "BIC": round(n * np.log(s / n) + k * np.log(n), 1)}
            for a, s, k in rows]


def main():
    cty, city = pd.read_csv(RES / "countries.csv"), pd.read_csv(RES / "cities.csv")
    x, y = cty.savings.values, cty.happiness.values
    R = {}
    R["main"], bt = describe(x, y)
    pd.DataFrame(bt, columns=["break", "before", "after", "change", "b0", "b1", "b2"]).to_csv(
        RES / "plateau_boot.csv", index=False)
    R["linear_slope"] = round(fit_line(x, y)[1][1] * 1000, 3)
    rho, p = spearmanr(x, y)
    R["spearman"] = {"rho": round(rho, 3), "ci": ci(spearman_boot(x, y)), "p": p}
    R["curves"] = curve_table(x, cty.net_salary.values, y)

    hi = cty[cty.savings > PLATEAU_CUT]
    R["high_group"] = {"cut": PLATEAU_CUT, "n": len(hi), "n_above_break": int((x > R["main"]["break"]).sum()),
                       "countries": hi.sort_values("savings").country.tolist()}
    for col in ["savings", "social_support", "freedom"]:
        r, pv = spearmanr(hi[col], hi.happiness)
        R["high_group"][col] = {"rho": round(r, 3), "ci": ci(spearman_boot(hi[col], hi.happiness)), "p": pv}

    # City level: a country's cities share one score, so whole countries are resampled
    R["city"], _ = describe(city.savings.values, city.happiness.values, city.country.values, test=False, n_boot=1000)
    R["city"]["rho"] = round(spearmanr(city.savings, city.happiness)[0], 3)
    save("plateau", R)
    print(R["main"]); print(R["curves"]); print(R["high_group"]["savings"], R["city"])


if __name__ == "__main__":
    main()
