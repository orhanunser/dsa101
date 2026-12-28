# Money, Social Support and Happiness in 87 Countries

**MHO DATA ANALYTICS** · Orhan Ünser, Hürriyet Ömer Asma, Mahmut Bilal Dönmez
DSA 101 Introduction to Data Science, Fall 2026 · Final project

**Question.** Does happiness stop rising with monthly savings, and what still moves with it when money is held fixed?

This repository rebuilds every number, table and figure of our paper from three raw CSV files.

## Run it

**Option 1 – notebook.** Open `MHO_DATA_ANALYTICS_Final.ipynb`, restart the kernel and choose *Run All*. It takes about a minute.
On Google Colab the first cell downloads this repository by itself.

**Option 2 – command line.**

```bash
pip install -r requirements.txt
python run_all.py
```

Both options write to `results/` and `figures/`. All random steps use seed 0. We tested with Python 3.14 and the versions listed in `requirements.txt`. With other library versions the last digit of a bootstrap interval or a boosting score can differ.

## Files

| Path | What it does |
|---|---|
| `data/raw/` | The three input files, unchanged |
| `src/common.py` | Settings (seed, number of resamples) and shared statistics |
| `src/step1_build_data.py` | Cleaning and merge: 266 → 242 cities → 87 countries |
| `src/step2_plateau.py` | Broken-line fit, break test, comparison of curve shapes |
| `src/step3_pca_clusters.py` | PCA on 29 price columns, k-means and Ward clusters |
| `src/step4_anomalies.py` | Countries far from the savings–happiness line |
| `src/step5_correlations.py` | 25 rank correlations and the partial correlations |
| `src/step6_model_shap.py` | Cross-validated models, ablation, SHAP values |
| `src/step7_robustness.py` | Break test on other samples and other definitions of savings; savings vs salary |
| `src/step8_figures.py` | The figures |
| `src/step9_tables.py` | The tables |
| `results/` | All output numbers (JSON, CSV, and `tables.md`) |
| `AI_USAGE_LOG.pdf` | How we used AI tools, what we decided, and what was corrected |

## Where each part of the paper comes from

| Paper | File |
|---|---|
| Tables I and II (cleaning, summary) | `results/data.json` |
| Fig. 1, Table III (main results) | `results/plateau.json`, `results/correlations.json` |
| Fig. 2 (after money) | `results/partial.csv` |
| Fig. 3 (SHAP), Table IV (models, ablation) | `results/model.json` |
| Table V (robustness) | `results/robustness.json`, `results/plateau.json` |
| Price scores and city groups | `results/structure.json` |
| Unusual countries | `results/anomalies.json` |

## Data

All three files were downloaded from Kaggle, where their uploaders label them CC0 (public domain).

| File | Kaggle dataset | Original source | Period |
|---|---|---|---|
| `cost-of-living.csv` | [Global Cost of Living](https://www.kaggle.com/datasets/mvieira101/global-cost-of-living) | [Numbeo](https://www.numbeo.com) | uploaded Nov–Dec 2022 |
| `uaScoresDataFrame.csv` | [City Quality of Life Dataset](https://www.kaggle.com/datasets/orhankaramancode/city-quality-of-life-dataset) | Teleport (service closed) | uploaded Aug 2020 |
| `WHR2024.csv` | [World Happiness Report 2024](https://www.kaggle.com/datasets/ajaypalsinghlo/world-happiness-report-2024) | [World Happiness Report](https://worldhappiness.report) | surveys 2021–2023 |

The original sources have their own terms: Numbeo asks for credit, and the World Happiness Report uses CC BY 4.0.

## Limits to keep in mind

- Happiness is measured per country, not per city.
- The evidence for a plateau is suggestive, not conclusive (p = 0.07).
- Everything here is a link between variables, not a cause.
