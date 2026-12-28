"""Step 8 - The three figures of the paper. Output: figures/fig1..fig3 (.png and .pdf)"""
import numpy as np
import pandas as pd

from common import FIG, GREY, NAVY, ORANGE, RES, design, load, plot_style

COL_W = 3.45                                             # width of one IEEE column, inches


def finish(fig, name):
    fig.savefig(FIG / f"{name}.png")
    fig.savefig(FIG / f"{name}.pdf")


def fig1(plt):
    c, bt, M = pd.read_csv(RES / "countries.csv"), pd.read_csv(RES / "plateau_boot.csv"), load("plateau")["main"]
    x, y, g = c.savings.values, c.happiness.values, np.linspace(c.savings.min(), c.savings.max(), 300)
    curves = np.array([design(g, r["break"]) @ [r.b0, r.b1, r.b2] for _, r in bt.iterrows()])
    lo, hi = np.percentile(curves, [2.5, 97.5], axis=0)
    beta = np.linalg.lstsq(design(x, M["break"]), y, rcond=None)[0]
    fig, ax = plt.subplots(figsize=(COL_W, 2.75), layout="constrained")
    ax.fill_between(g, lo, hi, color=NAVY, alpha=0.13, lw=0, label="95% bootstrap band")
    ax.scatter(x, y, s=11, color=GREY, edgecolor="white", lw=0.3, zorder=3)
    ax.plot(g, design(g, M["break"]) @ beta, color=NAVY, lw=1.6, zorder=4, label="broken-line fit")
    ax.axvline(M["break"], color=ORANGE, lw=1, ls="--", zorder=2, label=f"break point, ${M['break']:,.0f}")
    lab = {"Finland": (3, 3, "left"), "Switzerland": (0, 5, "center"), "United States": (3, -8, "center"),
           "South Korea": (4, -7, "left"), "Lebanon": (5, -2, "left"), "India": (5, -2, "left"),
           "Turkey": (-4, -7, "right"), "Mexico": (-4, 3, "right"), "Australia": (-3, 5, "center")}
    for k, (dx, dy, ha) in lab.items():
        r = c[c.country == k].iloc[0]
        ax.scatter(r.savings, r.happiness, s=13, color=ORANGE if r.savings > M["break"] else NAVY, zorder=5)
        ax.annotate(k, (r.savings, r.happiness), xytext=(dx, dy), textcoords="offset points", ha=ha, fontsize=6.8,
                    zorder=6)
    ax.set(xlabel="Median monthly savings (USD)", ylabel="Happiness, 0-10 ladder", ylim=(2.4, 8.6), xlim=(-1750, 3400))
    ax.xaxis.set_major_formatter(lambda v, _: f"{v:,.0f}".replace("-", "\u2212"))
    ax.legend(loc="lower right", frameon=False)
    finish(fig, "fig1_plateau")


def fig2(plt):
    p = pd.read_csv(RES / "partial.csv")
    keep = ["social_support", "gdp", "ua_environment", "ua_healthcare", "ua_tolerance", "freedom", "low_corruption",
            "ua_education", "ua_safety", "ua_leisure_culture"]
    p = p.set_index("factor").loc[keep].iloc[::-1]
    fig, ax = plt.subplots(figsize=(COL_W, 2.6), layout="constrained")
    i = np.arange(len(p))
    for off, lo, hi, r, col, mk, lab in [
            (0.15, "ci_low", "ci_high", "rho", NAVY, "o", "holding savings fixed"),
            (-0.15, "ci_low_salary", "ci_high_salary", "rho_salary", ORANGE, "s", "holding net salary fixed")]:
        ax.hlines(i + off, p[lo], p[hi], color=col, lw=1.1)
        ax.scatter(p[r], i + off, s=13, color=col, marker=mk, zorder=3, label=lab)
    ax.axvline(0, color="#555", lw=0.6)
    ax.set_yticks(i, p.label)
    ax.set_xlabel("Partial Spearman correlation (95% CI)")
    ax.xaxis.set_major_formatter(lambda v, _: f"{v:.1f}".replace("-", "\u2212"))
    fig.legend(loc="outside upper center", ncols=2, frameon=False)
    finish(fig, "fig2_after_money")


def fig3(plt):
    S = load("model")["shap"]
    names = ["social support", "quality of life", "money", "prices"]
    fig, ax = plt.subplots(figsize=(COL_W, 1.95), layout="constrained")
    i = np.arange(4)
    for off, key, col, lab in [(-0.19, "all", NAVY, "all 87 countries"), (0.19, "high", ORANGE, "18 high-savings countries")]:
        v = np.array([S[key][g]["share"] for g in names]) * 100
        e = np.array([S[key][g]["ci"] for g in names]).T * 100
        ax.barh(i + off, v, 0.34, color=col, alpha=0.55, label=lab)
        ax.errorbar(v, i + off, xerr=[v - e[0], e[1] - v], fmt="none", ecolor=col, elinewidth=1.1, capsize=2)
        for a, b, h in zip(v, i + off, e[1]):
            ax.text(h + 1.2, b, f"{a:.0f}%", va="center", fontsize=7)
    ax.set_yticks(i, [n.capitalize() for n in names])
    ax.invert_yaxis()
    ax.set(xlabel="Share of mean |SHAP| (%, with 95% CI)", xlim=(0, 64))
    fig.legend(loc="outside upper center", ncols=2, frameon=False)
    finish(fig, "fig3_shap")


def main():
    plt = plot_style()
    for f in (fig1, fig2, fig3):
        f(plt)
        plt.close("all")
    print("saved", sorted(p.name for p in FIG.glob("*.png")))


if __name__ == "__main__":
    main()
