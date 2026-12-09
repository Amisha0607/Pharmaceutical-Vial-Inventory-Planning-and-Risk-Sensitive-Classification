# Pharmaceutical Vial Inventory Risk & Decision Support

Th project is concept for a hypothetical pharmaceutical distributor supplying hospitals, pharmacies and retailers. All data are synthetic. The aim is to identify vial shortage and excess allocation (potential return) risks and estimate future vial requirements.

## Run the academic experiment

Open the project root in VS Code. On macOS:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python main.py
```

The ML workflow runs independently of the dashboard. It generates the source and feature datasets, planning data, model evaluations, forecasting results and figures in `data/` and `results/`.

## Optional dashboard

Open the bundled dashboard without retraining or installing dependencies:

```bash
open dashboard/index.html
```

To refresh the dashboard after rerunning the experiment, execute the following from the project root (with the virtual environment active):

```bash
python dashboard/build_dashboard.py
open dashboard/index.html
```

The dashboard build generates `data/planning_monthly.csv` and both self-contained HTML entry points inside `dashboard/`. If local-file access is restricted, run `python3 -m http.server 8000` from the project root and visit `http://localhost:8000/dashboard/`.

### Publish on GitHub Pages

Upload the contents of the project folder to a repository root. In Settings → Pages, select Deploy from a branch, `main`, and `/ (root)`. The live dashboard URL is `https://USERNAME.github.io/REPOSITORY/dashboard/`. The root README provides a [dashboard link](dashboard/index.html); on GitHub Pages use the `/dashboard/` URL. No backend or API key is required. Do not publish a report containing your university email.

## Data and chronological experiment

- Synthetic history: 2020 through December 6, 2026 (completed weekly records). Eight therapeutic categories; 2,896 records, 2,800 ML-ready after lag preparation.
- Training: 2020–2024 (1,992); validation: 2025 (416); test: 2026 through December 6 (392). All three classifiers use the original ten historical/known-stock features, five risk classes and asymmetric loss. Validation tunes C or tree depth; held-out test data are not used for training.
- For calendar reporting, weekly integer quantities are distributed over seven days, and dates before Jan 1, 2020 are excluded. Dec 7–8 are separately simulated partial-week records used only for reporting. These daily values are not independently observed transactions.
- Forecast origin: December 8, 2026. Forecast period: December 9–31, 2026 and January–March 2027, using demand from 52 weeks earlier, frozen at the last completed week. Forecast weekly totals are prorated to calendar days. Planned shipments equal the forecast point estimate, not optimized purchase orders. No future actual stock, shortages, returns or fill rates are invented.

## Updated results (bundled run)

| Model | MAP accuracy | Bayes accuracy | MAP cost | Bayes cost | Cost reduction |
|---|---:|---:|---:|---:|---:|
| Logistic Regression | 56.63% | 50.00% | 1.041 | 0.788 | 24.26% |
| RBF SVM | 56.38% | 50.77% | 1.074 | 0.801 | 25.42% |
| Random Forest | 54.85% | 43.88% | 1.176 | 1.061 | 9.76% |

Default shortage multiplier = 3. Logistic Regression has highest MAP accuracy and lowest Bayes penalty. SVM has the greatest relative penalty reduction. Costs are illustrative units, not measured financial savings. Accuracy and costs refer to 392 completed held-out observations per classifier, not future forecasts.

Demand forecasting is a separate simple seasonal naive baseline, not a classifier output. In a one-week-ahead 2026 backtest (392 observations), seasonal naive MAE = 34.49 vials, WAPE = 11.53%; trailing four-week mean MAE = 27.96, WAPE = 9.35%. The latter has lower error in this run; the seasonal naive forecast remains an illustrative seasonal multi-month benchmark. These results do not validate the multi-month horizon or establish forecast confidence intervals.

Forecast across eight categories: **7,892 vials for Dec 9–31, 2026; 30,757 vials for Jan–Mar 2027**. Observed simulated 2026 through Dec 8: demand 116,938; allocation 124,012; fill rate 92.0%; unmet 9,411; excess 16,485. Excess is a potential return proxy, not actual returned vials. There are no individual customer records, lead times, batch expiry, inventory carryover, or optimized supply decisions.

## Project structure

```text
Pharma_Vial_Inventory_Project/
├── main.py                    # Main ML experiment
├── forecast.py                # Demand forecast and backtest
├── requirements.txt           # Python dependencies
├── README.md
├── data/                      # Source and derived CSV datasets
├── results/                   # Metrics, predictions and figures
├── dashboard/                 # Optional presentation layer
│   ├── build_dashboard.py
│   ├── dashboard_template.html
│   ├── dashboard.html
│   └── index.html
└── documentation/             # Supporting report notes
    ├── report_update.md
```

The hidden `.gitignore` and `.nojekyll` files support GitHub publishing. The model and forecast implementations are unchanged from the MultiYear edition. The documentation files are supporting notes, not a final submission report.

The original Python workflow was tested previously. In this restructured edition, the dashboard builder was updated to locate the project data and write its HTML inside the dashboard folder. The revised global year filter was tested in Chromium against the bundled CSVs, including multi-year totals, forecast-only selection, filtered exports, and unavailable test-year states. Local-file navigation is restricted in the test environment; embedded HTML was tested directly. Dependency versions may cause small differences in results. Verify local execution on your own computer. The previous 2019 report must be updated to use the new split, results, forecast methodology and limitations. Disclose LLM assistance in the report and video as required by the course.

### Allocation what-if edition

The what-if workspace is an optional dashboard-only rule-based simulation; it is not a new ML model, inventory optimizer or proof of realized operational improvement. All original model, forecasting, data and result files were preserved. The dashboard was rebuilt and exercised in Chromium using the embedded HTML, including forecast and historical scenarios, dependent period selection, quantity edits, current/revised toggle, action application, reset, and all four tabs. Desktop viewports of 1280×720, 1366×768 and 1440×900 were checked for absence of page-level scrolling. Direct `file://` navigation is blocked in the test environment; verify on your local machine.
