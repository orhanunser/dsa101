"""Step 3 - PCA on prices, then city groups (k-means checked against Ward). Happiness is never an input.
Output: results/structure.json, results/city_scores.csv"""
import numpy as np
import pandas as pd
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.preprocessing import StandardScaler

from common import RES, SEED, save
from step1_build_data import PCA_COLS

QOL6 = ["ua_safety", "ua_healthcare", "ua_tolerance", "ua_leisure_culture", "ua_outdoors", "ua_environment"]


def main():
    df = pd.read_csv(RES / "cities.csv")
    Z = StandardScaler().fit_transform(np.log1p(df[PCA_COLS]))
    pca = PCA().fit(Z)
    W = pca.components_[:2].copy()
    W[0] *= np.sign(W[0][PCA_COLS.index("net_salary")])       # fix signs: PC1 up = pricier, richer
    W[1] *= np.sign(W[1][PCA_COLS.index("gasoline_1l")])      # PC2 up = European-style price mix
    S = Z @ W.T
    df["pc1"], df["pc2"], df["qol"] = S[:, 0], S[:, 1], df[QOL6].mean(axis=1)
    load = pd.DataFrame(W.T, index=PCA_COLS, columns=["pc1", "pc2"])
    R = {"n_columns": len(PCA_COLS), "explained": pca.explained_variance_ratio_[:5].round(4).tolist(),
         "cumulative_2": round(float(pca.explained_variance_ratio_[:2].sum()), 4),
         "pc1_positive_loadings": int((load.pc1 > 0).sum()),
         "pc2_top": load.pc2.reindex(load.pc2.abs().sort_values(ascending=False).index[:6]).round(3).to_dict(),
         "pc2_by_continent": df.groupby("continent").pc2.mean().round(2).to_dict()}

    X = StandardScaler().fit_transform(df[["pc1", "pc2", "qol"]])
    rng, table = np.random.default_rng(SEED), []
    for k in range(2, 7):
        km = KMeans(k, n_init=50, random_state=SEED).fit(X)
        wd = AgglomerativeClustering(k, linkage="ward").fit(X)
        stab = []
        for _ in range(50):
            i = rng.integers(0, len(X), len(X))
            u = np.unique(i)
            stab.append(adjusted_rand_score(
                km.labels_[u], KMeans(k, n_init=10, random_state=1).fit(X[i]).predict(X[u])))
        table.append({"k": k, "silhouette": round(silhouette_score(X, km.labels_), 3),
                      "ari_ward": round(adjusted_rand_score(km.labels_, wd.labels_), 2),
                      "stability": round(float(np.mean(stab)), 2)})
    R["k_table"] = table
    km = KMeans(3, n_init=50, random_state=SEED).fit(X)
    order = pd.Series(df.savings.values).groupby(km.labels_).mean().sort_values().index
    names = dict(zip(order, ["low savings", "balanced", "high savings"]))
    df["group"] = [names[v] for v in km.labels_]
    R["groups"] = df.groupby("group").agg(n=("city", "size"), savings=("savings", "mean"), qol=("qol", "mean"),
                                          happiness=("happiness", "mean"),
                                          us_share=("country", lambda s: (s == "United States").mean())
                                          ).round(3).to_dict("index")
    df[["city", "country", "continent", "savings", "happiness", "pc1", "pc2", "qol", "group"]].to_csv(
        RES / "city_scores.csv", index=False)
    save("structure", R)
    print(R["explained"], R["pc1_positive_loadings"], table, R["groups"], sep="\n")


if __name__ == "__main__":
    main()
