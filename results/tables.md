
### cleaning

| Step | Cities left |
|---|---|
| Teleport cities (one duplicate name removed) | 265 |
| Matched with a city in the price file | 248 |
| Country has a happiness score | 243 |
| Salary, rent and other key prices present | 242 |
| Countries after taking city medians | 87 |

### summary

| Variable | Mean | SD | Min | Median | Max |
|---|---|---|---|---|---|
| Net salary (USD/month) | 1,468 | 1,319 | 196 | 941 | 5,968 |
| Cost of living (USD/month) | 1,258 | 650 | 356 | 1,131 | 3,393 |
| Savings (USD/month) | 198 | 806 | −1,634 | −83 | 3,027 |
| Happiness (0–10) | 6.05 | 0.91 | 2.71 | 6.19 | 7.74 |
| Social support (WHR) | 1.28 | 0.22 | 0.47 | 1.35 | 1.62 |
| Safety (0–10) | 7.53 | 1.20 | 5.06 | 7.55 | 10.00 |
| Healthcare (0–10) | 6.30 | 1.59 | 2.86 | 6.40 | 8.95 |
| Tolerance (0–10) | 6.48 | 2.02 | 1.41 | 6.88 | 9.71 |
| Environment (0–10) | 5.00 | 2.28 | 1.00 | 4.53 | 9.26 |

### main

| Quantity | Estimate | 95% CI | p |
|---|---|---|---|
| Spearman ρ, savings and happiness | 0.64 | [0.48, 0.75] | <0.001 |
| Break point (USD/month) | 1,200 | [0, 1,550] | 0.069* |
| Slope before the break | 0.91 | [0.39, 1.72] | – |
| Slope after the break | −0.05 | [−0.72, 0.84] | – |
| Change of slope | −0.96 | [−1.72, 0.56] | – |
| ρ of savings, 18 high-savings countries | −0.13 | [−0.59, 0.38] | 0.60 |
| ρ of social support, same 18 | 0.80 | [0.49, 0.95] | <0.001 |
| Partial ρ, social support given savings | 0.63 | [0.45, 0.77] | <0.001† |
| Partial ρ, environment given savings | 0.59 | [0.43, 0.71] | <0.001† |
| Partial ρ, healthcare given savings | 0.57 | [0.39, 0.71] | <0.001† |
| Partial ρ, tolerance given savings | 0.48 | [0.29, 0.64] | <0.001† |
| Partial ρ, freedom given savings | 0.47 | [0.28, 0.64] | <0.001† |

### models

| Model | R² | 95% CI | MAE |
|---|---|---|---|
| Mean of training countries | −0.03 | [−0.10, 0.00] | 0.69 |
| Savings only (broken line) | 0.38 | [0.19, 0.49] | 0.55 |
| Log net salary only‡ | 0.49 | [0.34, 0.61] | 0.48 |
| Ridge, all 8 inputs | 0.72 | [0.60, 0.81] | 0.36 |
| Gradient boosting, all 8 inputs | 0.68 | [0.54, 0.79] | 0.39 |
| Ridge, 29 raw price columns | 0.69 | [0.56, 0.79] | 0.37 |
| Ridge, no price columns | 0.73 | [0.62, 0.81] | 0.36 |
| Ridge, no social support‡ | 0.59 | [0.43, 0.72] | 0.44 |
| Log salary + social support‡ | 0.75 | [0.62, 0.83] | 0.34 |

### robust

| Sample or definition | n | Break | Before | After | 95% CI, after | p |
|---|---|---|---|---|---|---|
| Main analysis | 87 | 1,200 | 0.91 | −0.05 | [−0.72, 0.84] | 0.069 |
| Without the 7 anomalous countries | 80 | 1,200 | 0.72 | 0.00 | [−0.72, 0.69] | 0.028 |
| Without Lebanon | 86 | 1,350 | 0.80 | −0.07 | [−0.70, 1.00] | 0.028 |
| Countries with 2+ cities | 33 | 1,250 | 0.91 | −0.10 | [−0.74, 1.30] | 0.058 |
| High-quality price rows only | 87 | 1,200 | 0.91 | −0.05 | [−0.68, 0.87] | 0.068 |
| Savings = salary − rent | 87 | 1,850 | 0.81 | −0.06 | [−0.85, 0.58] | 0.015 |
| Half of the non-rent basket | 87 | 1,450 | 0.88 | −0.03 | [−0.80, 0.63] | 0.030 |
| Rent outside the centre | 87 | 1,350 | 0.95 | −0.08 | [−0.77, 0.61] | 0.058 |
| City level | 242 | 1,100 | 0.88 | −0.07 | [−0.22, 0.35] | – |