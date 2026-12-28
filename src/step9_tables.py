"""Step 9 - The tables of the paper, built only from results/*.json. Output: results/tables.md"""
from common import RES, load


def num(v, d=2):
    s = f"{v:,.{d}f}"
    if float(s.replace(",", "")) == 0:                    # no "-0.00"
        s = s.lstrip("-")
    return s.replace("-", "\u2212")


def rng(c, d=2):
    return f"[{num(c[0], d)}, {num(c[1], d)}]"


def pval(p):
    return "<0.001" if p < 0.001 else f"{p:.3f}" if p < 0.1 else f"{p:.2f}"


def tables():
    D, P, C, M, A, X = (load(k) for k in ("data", "plateau", "correlations", "model", "anomalies", "robustness"))
    T = {}
    T["cleaning"] = (["Step", "Cities left"], [
        ["Teleport cities (one duplicate name removed)", num(D["teleport_used"], 0)],
        ["Matched with a city in the price file", num(D["matched_with_prices"], 0)],
        ["Country has a happiness score", num(D["with_happiness"], 0)],
        ["Salary, rent and other key prices present", num(D["final_cities"], 0)],
        ["Countries after taking city medians", num(D["countries"], 0)]])
    lab = {"net_salary": ("Net salary (USD/month)", 0), "total_cost": ("Cost of living (USD/month)", 0),
           "savings": ("Savings (USD/month)", 0), "happiness": ("Happiness (0\u201310)", 2),
           "social_support": ("Social support (WHR)", 2), "ua_safety": ("Safety (0\u201310)", 2),
           "ua_healthcare": ("Healthcare (0\u201310)", 2), "ua_tolerance": ("Tolerance (0\u201310)", 2),
           "ua_environment": ("Environment (0\u201310)", 2)}
    T["summary"] = (["Variable", "Mean", "SD", "Min", "Median", "Max"], [
        [n, *(num(D["country_summary"][k][s], d) for s in ("mean", "sd", "min", "median", "max"))]
        for k, (n, d) in lab.items()])

    m, h = P["main"], P["high_group"]
    part = C["partial"]
    T["main"] = (["Quantity", "Estimate", "95% CI", "p"], [
        ["Spearman \u03c1, savings and happiness", num(P["spearman"]["rho"]), rng(P["spearman"]["ci"]), pval(P["spearman"]["p"])],
        ["Break point (USD/month)", num(m["break"], 0), rng(m["break_ci"], 0), pval(m["break_test"]["p"]) + "*"],
        ["Slope before the break", num(m["slope_before"]), rng(m["slope_before_ci"]), "\u2013"],
        ["Slope after the break", num(m["slope_after"]), rng(m["slope_after_ci"]), "\u2013"],
        ["Change of slope", num(m["slope_change"]), rng(m["slope_change_ci"]), "\u2013"],
        [f"\u03c1 of savings, {h['n']} high-savings countries", num(h["savings"]["rho"]), rng(h["savings"]["ci"]), pval(h["savings"]["p"])],
        [f"\u03c1 of social support, same {h['n']}", num(h["social_support"]["rho"]), rng(h["social_support"]["ci"]), pval(h["social_support"]["p"])],
        *[[f"Partial \u03c1, {n} | savings", num(part[k]["rho"]), rng([part[k]["ci_low"], part[k]["ci_high"]]), pval(part[k]["p_holm"]) + "\u2020"]
          for k, n in [("social_support", "social support"), ("ua_environment", "environment"),
                       ("ua_healthcare", "healthcare"), ("ua_tolerance", "tolerance"), ("freedom", "freedom")]]])

    names = [("mean", "Mean of training countries"), ("savings", "Savings only (broken line)"),
             ("log_salary", "Log net salary only\u2021"), ("ridge", "Ridge, all 8 inputs"),
             ("boosting", "Gradient boosting, all 8 inputs"), ("raw_prices", "Ridge, 29 raw price columns"),
             ("no_prices", "Ridge, no price columns"), ("no_social", "Ridge, no social support\u2021"),
             ("salary_plus_social", "Log salary + social support\u2021")]
    T["models"] = (["Model", "R\u00b2", "95% CI", "MAE"], [
        [n, num(M["cv"][k]["R2"]), rng(M["cv"][k]["R2_ci"]), num(M["cv"][k]["MAE"])] for k, n in names])

    rows = [["Main analysis", m["n"], m]]
    rows += [[k[0].upper() + k[1:].replace(" - ", " \u2212 "), v["n"], v] for k, v in X["plateau"].items()] + [["City level", P["city"]["n"], P["city"]]]
    T["robust"] = (["Sample or definition", "n", "Break", "Before", "After", "95% CI, after", "p"], [
        [a, str(n), num(v["break"], 0), num(v["slope_before"]), num(v["slope_after"]), rng(v["slope_after_ci"]),
         pval(v["break_test"]["p"]) if "break_test" in v else "\u2013"] for a, n, v in rows])
    return T


def main():
    out = []
    for name, (head, rows) in tables().items():
        out += [f"\n### {name}\n", "| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
        out += ["| " + " | ".join(r).replace("| savings", "given savings") + " |" for r in rows]
    text = "\n".join(out)
    (RES / "tables.md").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
