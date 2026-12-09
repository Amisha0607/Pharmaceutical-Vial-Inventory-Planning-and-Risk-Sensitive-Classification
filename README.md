# Pharmaceutical Inventory Intelligence

### Machine Learning | Risk Analytics | Bayesian Decision Support

![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-150458?style=for-the-badge&logo=pandas&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-013243?style=for-the-badge&logo=numpy&logoColor=white)
![GitHub Pages](https://img.shields.io/badge/GitHub_Pages-222222?style=for-the-badge&logo=github&logoColor=white)

[**Live Interactive Dashboard**]([Live Interactive Dashboard](https://amisha0607.github.io/Pharmaceutical-Vial-Inventory-Planning-and-Risk-Sensitive-Classification/dashboard/))

---

## Overview

An end-to-end machine learning and decision-support framework designed to address pharmaceutical inventory planning challenges.

The project combines predictive analytics, Bayesian Decision Theory, demand forecasting, and interactive scenario analysis to identify inventory risks and support informed allocation decisions.

The framework models a hypothetical pharmaceutical distributor supplying hospitals, pharmacies, and retailers, using synthetically generated data to simulate demand and inventory behavior.

## Business Problem

Pharmaceutical inventory management requires balancing product availability with the risk of excessive inventory.

- **Under-allocation:** Insufficient inventory may lead to medicine shortages.
- **Over-allocation:** Excess inventory may result in unused products, expiration, and potential returns.
- **Balanced allocation:** Maintaining inventory within acceptable demand coverage levels.

Traditional predictive models focus primarily on classification accuracy. However, the operational consequences of incorrect predictions are not always equal.

This project explores how machine learning can incorporate these differences to support risk-sensitive business decisions.

## Project Objectives

- Predict inventory risk before actual demand is realized.
- Compare multiple machine learning approaches.
- Incorporate asymmetric operational penalties into classification decisions.
- Estimate future pharmaceutical vial requirements.
- Evaluate alternative inventory allocation scenarios.
- Translate analytical findings into actionable business insights.

## Solution Architecture

```mermaid
flowchart TD
    A[Synthetic Demand and Allocation Data] --> B[Data Processing]
    B --> C[Feature Engineering]
    C --> D[Machine Learning Models]

    D --> E[Logistic Regression]
    D --> F[Support Vector Machine]
    D --> G[Random Forest]

    E --> H[Class Probability Estimation]
    F --> H
    G --> H

    H --> I[MAP Classification]
    H --> J[Minimum Expected Bayes Risk]

    I --> K[Model Evaluation]
    J --> K

    A --> L[Demand Forecasting]

    K --> M[Decision Support]
    L --> M

    M --> N[Interactive Dashboard]
    N --> O[Inventory What-If Analysis]
```

## Methodology

### 1. Synthetic Data Generation

A controlled data-generation framework simulates pharmaceutical demand and inventory allocation across therapeutic product categories.

The simulation incorporates:

- Category-specific demand patterns
- Seasonal demand fluctuations
- Long-term demand growth
- Random demand variability
- Historical consumption patterns
- Inventory allocation uncertainty

All data used in this project are synthetic and do not represent confidential pharmaceutical or patient information.

### 2. Feature Engineering

Historical demand and inventory information are transformed into predictive features.

| Feature Group | Description |
| --- | --- |
| Lag Features | Historical demand at multiple time intervals |
| Rolling Statistics | Recent demand trends and variability |
| Seasonal Features | Cyclical representation of annual demand patterns |
| Inventory Features | Planned inventory allocation |
| Relative Allocation | Inventory allocation compared with historical demand |

Chronological data partitioning is used to preserve the temporal structure of the problem and prevent future information from influencing model training.

### 3. Inventory Risk Classification

Inventory allocation is classified into five risk categories.

| Risk Category | Business Interpretation | Indicative Action |
| --- | --- | --- |
| Critical Shortage | Significant under-allocation | Review expedited replenishment |
| Potential Shortage | Insufficient inventory buffer | Review buffer increase |
| Balanced Allocation | Acceptable demand coverage | Maintain planned allocation |
| Potential Return Risk | Moderate excess inventory | Review redistribution |
| High Return Risk | Significant over-allocation | Review further shipments |

These classifications provide a structured approach to identifying inventory exposure and reviewing potential operational responses.

### 4. Machine Learning Models

Three supervised learning approaches are implemented and evaluated.

| Model | Approach | Purpose |
| --- | --- | --- |
| Multinomial Logistic Regression | Linear probabilistic classification with Elastic Net regularization | Interpretable predictive baseline |
| Support Vector Machine | Nonlinear classification using an RBF kernel | Capture complex feature relationships |
| Random Forest | Ensemble of randomized decision trees | Model nonlinear interactions and evaluate feature importance |

The workflow includes feature preprocessing, hyperparameter selection, probability estimation, and held-out performance evaluation.

### 5. Bayesian Decision Theory

The primary experimental component investigates cost-sensitive classification.

Conventional Maximum A Posteriori (MAP) classification selects the most probable risk category.

Minimum Expected Bayes Risk instead considers both the probability of each outcome and the consequences of making an incorrect decision.

The expected risk of a decision is defined as:

$$
R(i \mid x) = \sum_j L(i,j)P(C_j \mid x)
$$

Where:

- $L(i,j)$ represents the penalty for predicting class $i$ when the actual class is $j$.
- $P(C_j \mid x)$ represents the estimated probability of class $j$.

The project introduces an asymmetric loss function that assigns greater penalties to decisions that underestimate shortage severity.

Both decision rules are evaluated using identical trained classifiers, isolating the effect of cost-sensitive decision-making.

### 6. Experimental Evaluation

The experimental framework evaluates models beyond conventional prediction accuracy.

Evaluation criteria include:

- Classification accuracy
- Macro F1 score
- Critical-shortage recall
- Confusion matrices
- Mean operational penalty
- Feature importance
- Penalty sensitivity analysis

The sensitivity experiment investigates how changing the relative importance of shortage prevention affects classification accuracy, risk detection, and simulated operational penalties.

### 7. Demand Forecasting

A separate forecasting component estimates future pharmaceutical vial requirements using historical demand patterns.

Forecasting approaches include:

- Seasonal naive forecasting
- Rolling-average forecasting

Historical backtesting is performed using Mean Absolute Error (MAE) and Weighted Absolute Percentage Error (WAPE).

Forecasts provide indicative demand requirements rather than optimized shipment or purchasing decisions.

---

## Key Findings

- Cost-sensitive classification can reduce simulated operational penalties compared with conventional probability-based classification.
- Higher classification accuracy does not necessarily produce better decisions under asymmetric loss.
- Historical demand and relative inventory allocation are important predictors of inventory risk.
- Increasing shortage penalties can improve shortage detection at the expense of overall accuracy.
- Simpler forecasting and classification methods provide useful baselines before introducing more complex approaches.

Detailed experimental outputs, evaluation metrics, and analytical figures are available in the [`results/`](results/) directory.

---

## Interactive Decision-Support Dashboard

The project includes a standalone interactive dashboard that translates analytical outputs into business-oriented insights.

### Portfolio Overview

- Historical demand and inventory trends
- Inventory coverage and fulfillment analysis
- Potential shortage and return exposure
- Future demand projections
- Year, period, and therapeutic category filters

### Model Performance

- Comparative classifier performance
- Confusion matrix analysis
- Hyperparameter evaluation
- Feature importance
- Forecasting performance

### Bayesian Experiment

- Class probability exploration
- MAP and Bayesian decision comparison
- Interactive penalty adjustment
- Expected-risk analysis
- Recommended operational actions

### Inventory What-If Analysis

- Current versus revised inventory allocation
- Adjustable shipment quantities
- Suggested operational responses
- Before-and-after KPI comparison
- Estimated shortage and excess inventory exposure

The what-if analysis is a rule-based simulation designed to support scenario exploration rather than an inventory optimization algorithm.

**[Explore the Live Dashboard](https://amisha0607.github.io/Pharmaceutical-Vial-Inventory-Planning-and-Risk-Sensitive-Classification/dashboard/)**

---

## Technology Stack

| Technology | Application |
| --- | --- |
| Python | Core analytical implementation |
| NumPy | Numerical computations |
| Pandas | Data processing and feature engineering |
| Scikit-Learn | Machine learning and model evaluation |
| Matplotlib | Experimental visualization |
| HTML, CSS, JavaScript | Interactive dashboard |
| GitHub Pages | Static dashboard deployment |
| Git | Version control |

## Project Structure

```text
Pharmaceutical-Inventory-Planning/
│
├── main.py
├── forecast.py
├── requirements.txt
├── README.md
│
├── data/
│   ├── synthetic_inventory.csv
│   ├── ml_dataset.csv
│   ├── planning_daily.csv
│   └── planning_monthly.csv
│
├── results/
│   ├── Classification Metrics
│   ├── Model Predictions
│   ├── Sensitivity Analysis
│   ├── Forecast Evaluation
│   └── Analytical Figures
│
├── dashboard/
│   ├── build_dashboard.py
│   ├── dashboard_template.html
│   ├── dashboard.html
│   └── index.html
│
└── documentation/
    └── report_update.md
```

The core machine learning workflow operates independently of the dashboard, allowing the experiments to be reproduced without running the visualization layer.

---

## Getting Started

### Clone the Repository

```bash
git clone https://github.com/Amisha0607/Pharmaceutical-Vial-Inventory-Planning-and-Risk-Sensitive-Classification.git
cd Pharmaceutical-Vial-Inventory-Planning-and-Risk-Sensitive-Classification
```

### Configure the Python Environment

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### Run the Machine Learning Workflow

```bash
python main.py
```

This generates the synthetic dataset, processed features, classification results, Bayesian experiments, forecasting outputs, and analytical figures.

### Run the Dashboard Locally

The bundled dashboard can be opened without retraining the models.

```bash
open dashboard/index.html
```

Alternatively, launch a local server:

```bash
python3 -m http.server 8000
```

Navigate to:

```text
http://localhost:8000/dashboard/
```

### Rebuild the Dashboard

After regenerating the analytical outputs:

```bash
python dashboard/build_dashboard.py
```

The dashboard is self-contained and does not require a backend server, database connection, or external API key.

---

## Business Applications

The framework demonstrates potential applications across:

- Pharmaceutical supply chain analytics
- Inventory risk management
- Demand planning
- Distribution and replenishment planning
- Predictive business intelligence
- Cost-sensitive decision-making
- Operational scenario analysis

## Limitations

This project is a proof of concept built using synthetic data.

Operational penalties represent illustrative loss values rather than actual financial costs. Excess allocation is used as a proxy for potential returns, not confirmed product returns.

The current framework does not explicitly model individual customer inventories, product expiration dates, replenishment lead times, or supply capacity constraints.

Validation using real operational data would be required before production deployment.

## Future Enhancements

Potential extensions include:

- Customer-level demand and inventory modeling
- Regional and epidemiological demand indicators
- Product expiration and batch-level inventory tracking
- Supplier reliability and replenishment lead times
- Historical customer return behavior
- Market and competitor dynamics
- Probability calibration and model robustness analysis
- Advanced forecasting with uncertainty estimation
- Financially calibrated operational loss functions
- Constrained inventory and shipment optimization

---

## References

- Bishop, C. M. — Pattern Recognition and Machine Learning.
- Zou, H. & Hastie, T. — Regularization and Variable Selection via the Elastic Net.
- Cortes, C. & Vapnik, V. — Support-Vector Networks.
- Breiman, L. — Random Forests.
- Hyndman, R. J. & Athanasopoulos, G. — Forecasting: Principles and Practice.
- [Scikit-Learn Documentation](https://scikit-learn.org/stable/)

## Author

**Amisha**

Project interests: Machine Learning, Applied Optimization, Pharmaceutical Analytics, Risk Modeling, and Business Intelligence.

The project concept, analytical objectives, experimental structure, and business logic were independently developed. Generative AI assisted with implementation, debugging, dashboard development, and documentation refinement.

---

*Turning predictive analytics into informed business decisions.*
