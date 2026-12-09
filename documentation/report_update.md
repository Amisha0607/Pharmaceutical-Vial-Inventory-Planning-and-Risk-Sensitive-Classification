# Report update — revised experiment (replace prior 2019 results)

## Problem
A hypothetical distributor seeks to identify shortages and excess vial allocations to hospitals and retailers while estimating the quantity to ship in upcoming periods. Eight fictional therapeutic categories are simulated, not actual firms or customer records. Excess allocations are a proxy for potential returns.

## Methods
Demand generator and classification framework are unchanged in structure: historical lags, rolling moments, seasonal encoding, allocated stock and stock-to-history ratio, three classifiers, validation tuning, MAP and asymmetric Bayes expected loss. Training 2020–24 (1,992), validation 2025 (416), test 2026 through Dec 6 (392); 2,896 synthetic weekly observations, 2,800 usable. Separately, for portfolio reporting, allocate weekly integer totals across calendar days, add independently simulated Dec 7–8 partial records (reporting only), and forecast Dec 9–Mar 31 using a 52-week seasonal naive demand baseline. Planned shipments = point forecast, not an optimized replenishment order. All future observed outcome columns are blank.

## Results
| Model | MAP accuracy | Bayes accuracy | MAP penalty | Bayes penalty | Reduction |
|---|---:|---:|---:|---:|---:|
| Logistic Regression | 56.63% | 50.00% | 1.041 | 0.788 | 24.26% |
| RBF SVM | 56.38% | 50.77% | 1.074 | 0.801 | 25.42% |
| Random Forest | 54.85% | 43.88% | 1.176 | 1.061 | 9.76% |

Logistic Regression has highest MAP accuracy and lowest simulated Bayes penalty at weight 3; SVM yields largest relative reduction. Lower classification accuracy does not necessarily imply higher loss. Random Forest's critical-shortage recall falls under Bayes in this run, so the cost-sensitive rule is not uniformly superior on every metric. Use `results/metrics.csv` and the updated plots for detailed analysis.

One-week-ahead forecasting backtest on 392 completed 2026 observations: seasonal naive MAE 34.49 and WAPE 11.53%; previous four-week mean MAE 27.96 and WAPE 9.35%. Seasonal naive is an illustrative longer-horizon benchmark, not the best one-step forecast. The demand projection is 7,892 vials for Dec 9–31, 2026 and 30,757 for 2027 Q1. A single fixed forecast origin, synthetic assumptions, lack of prediction intervals, no long-horizon validation, no actual returns or individual customer data, and no inventory optimization limit interpretation.

## Dashboard and submission
Portfolio overview provides calendar rollups, shipment forecasts, and observed-vs-projected distinctions. Model performance evaluates held-out data with interactive filters. Bayesian experiment changes penalty assumptions. Business rules documents calculations. Add your repository and GitHub Pages URLs to your final report. The report PDF must be submitted separately from the ZIP. Review the generated results and explain your contribution, and document LLM usage accurately in the writeup and video.

### Optional allocation what-if demonstration
Portfolio Overview includes a deterministic before/after scenario based on one selected category and period. Historical demand and forecast demand are separate scenario bases. The user changes whole-vial allocations against fixed demand and compares coverage, fill rate, shortfall, excess-as-return-proxy and ratio-based class. Suggested operational actions translate the five risk classes into illustrative review steps. These scenario classifications are not new ML predictions; no model retraining, actual shipment changes, causal effect or inventory optimization is claimed. Aggregate scenario gaps may offset within a period, unlike observed daily gap totals. The original experiment results are unchanged.
