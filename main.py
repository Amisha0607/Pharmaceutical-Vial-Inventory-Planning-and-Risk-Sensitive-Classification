from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use('Agg')
import matplotlib.pyplot as plt

from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    recall_score,
    ConfusionMatrixDisplay,
)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

SEED = 5521
ROOT = Path(__file__).resolve().parent
CLASSES = np.arange(5)
CATEGORIES = ['M01AB', 'M01AE', 'N02BA', 'N02BE', 'N05B', 'N05C', 'R03', 'R06']


# -----------------------------------------------------------------------------
# 1. Synthetic data generation
# -----------------------------------------------------------------------------

def generate_data():
    """Generate weekly demand and stock for eight fictional product lines."""
    rng = np.random.default_rng(SEED)
    dates = pd.date_range('2020-01-05', '2026-12-06', freq='W-SUN')
    records = []

    for k, category in enumerate(CATEGORIES):
        # Different product categories have different baseline demand levels.
        base = 150 + 30 * k
        t = np.arange(len(dates))

        # Demand = baseline * (1 + seasonality + trend + random noise).
        # The sine term produces an annual cycle (52 weeks), with a category-
        # specific phase. Gaussian noise represents unpredictable variation.
        demand = base * (
            1
            + 0.15 * np.sin(2 * np.pi * t / 52 + k / 2)
            + 0.0005 * t
            + rng.normal(0, 0.12, len(t))
        )

        # Demand is measured in whole units and must be positive.
        demand = np.maximum(1, np.rint(demand)).astype(int)

        # Stock is planned using previous weeks' demand, not current demand.
        # The random multiplier simulates under- or over-allocation.
        for i, date in enumerate(dates):
            historical = demand[max(0, i - 4):i].mean() if i else base
            stock = max(1, round(historical * rng.uniform(0.65, 1.45)))
            records.append([date, category, demand[i], stock])

    df = pd.DataFrame(
        records,
        columns=['week', 'category', 'demand', 'stock'],
    )

    # Define the target using actual demand and available stock.
    # Class 0: ratio < 0.75        (critical shortage)
    # Class 1: 0.75 <= ratio < 0.90 (low buffer)
    # Class 2: 0.90 <= ratio <= 1.10 (balanced)
    # Class 3: 1.10 < ratio <= 1.30 (surplus)
    # Class 4: ratio > 1.30        (severe surplus)
    # Current demand is used for the target, never as a same-week predictor.
    ratio = df['stock'] / df['demand']
    df['risk_class'] = np.select(
        [ratio < 0.75, ratio < 0.90, ratio <= 1.10, ratio <= 1.30],
        [0, 1, 2, 3],
        default=4,
    )

    return df


# -----------------------------------------------------------------------------
# 2. Feature engineering
# -----------------------------------------------------------------------------


def prepare_features(df):
    """Use historical demand and stock known at the beginning of the week."""
    df = df.sort_values(['category', 'week']).copy()
    grouped = df.groupby('category')['demand']

    # Lag features capture previous demand at different time intervals.
    # Grouping by category prevents mixing demand from different products.
    for lag in [1, 2, 4, 12]:
        df[f'lag_{lag}'] = grouped.shift(lag)

    # Shift first so the rolling statistics exclude the current week's demand.
    df['mean_4'] = grouped.transform(lambda x: x.shift(1).rolling(4).mean())
    df['std_4'] = grouped.transform(lambda x: x.shift(1).rolling(4).std())

    # Encode the week of the year cyclically: the end and beginning of a year
    # should be close together in feature space, not far apart.
    week = df['week'].dt.isocalendar().week.astype(float)
    df['week_sin'] = np.sin(2 * np.pi * week / 52)
    df['week_cos'] = np.cos(2 * np.pi * week / 52)

    # Compare known stock against recent average demand. This is an available
    # estimate of inventory adequacy, unlike stock / current actual demand.
    df['stock_to_history'] = df['stock'] / df['mean_4']

    features = [
        'lag_1',
        'lag_2',
        'lag_4',
        'lag_12',
        'mean_4',
        'std_4',
        'week_sin',
        'week_cos',
        'stock',
        'stock_to_history',
    ]

    # Early observations do not have enough history for the 12-week lag.
    return df.dropna(subset=features).reset_index(drop=True), features


# -----------------------------------------------------------------------------
# 3. Asymmetric loss matrix for Bayesian decision theory
# -----------------------------------------------------------------------------


def make_loss_matrix(weight=3):
    # Rows are predicted classes; columns are actual classes.
    # delta[i, j] = i - j, where i is the prediction and j is the true class.
    # A positive delta means the predicted inventory level is too optimistic.
    # Penalize this error more heavily because it can conceal a shortage.
    # Squaring delta makes larger classification errors more expensive.
    # These are illustrative penalty units, not measured financial costs.
    delta = CLASSES[:, None] - CLASSES[None, :]

    return np.where(delta > 0, weight * delta ** 2, delta ** 2)


# -----------------------------------------------------------------------------
# 4. Main experiment
# -----------------------------------------------------------------------------


def main():
    # Create output folders next to this script and save both raw and ML data.
    data_dir = ROOT / 'data'
    results_dir = ROOT / 'results'
    data_dir.mkdir(exist_ok=True)
    results_dir.mkdir(exist_ok=True)

    raw = generate_data()
    raw.to_csv(data_dir / 'synthetic_inventory.csv', index=False)

    df, features = prepare_features(raw)
    df.to_csv(data_dir / 'ml_dataset.csv', index=False)

    # Build future planning projections from completed historical weeks.
    from forecast import build_planning_data

    build_planning_data(raw, data_dir, results_dir)

    # 4.1 Chronological split and basic data checks
    # Train on the past, tune on validation data, and evaluate on the future.
    # This mimics a weekly forecasting task instead of randomly mixing years.
    train = df[df.week.dt.year <= 2024]
    val = df[df.week.dt.year == 2025]
    test = df[df.week.dt.year == 2026]

    for name, split in [('Train', train), ('Validation', val), ('Test', test)]:
        print(
            f'{name}: {len(split)} rows; class counts:',
            split.risk_class.value_counts().sort_index().to_dict(),
        )
        assert set(split.risk_class) == set(CLASSES), 'Missing class in split'

    counts = pd.DataFrame({
        name: split.risk_class.value_counts().reindex(CLASSES, fill_value=0)
        for name, split in [('Train', train), ('Validation', val), ('Test', test)]
    })
    counts.to_csv(results_dir / 'class_counts.csv', index_label='risk_class')

    # Verify that the split dates are ordered and do not overlap.
    assert train.week.max() < val.week.min() and val.week.max() < test.week.min()

    # Spot-check target leakage: changing one week's actual demand must not
    # change the predictors for that same week. Later lag values may change.
    altered = raw.copy()
    idx = altered.index[altered.category.eq(CATEGORIES[0])][30]
    altered.loc[idx, 'demand'] *= 2
    changed, _ = prepare_features(altered)
    mask = (
        (df.category == altered.loc[idx, 'category'])
        & (df.week == altered.loc[idx, 'week'])
    )
    assert np.allclose(df.loc[mask, features], changed.loc[mask, features])

    # 4.2 Exploratory data analysis (EDA)
    # Inspect class imbalance across the three splits.
    ax = counts.plot.bar(
        rot=0,
        figsize=(7, 4),
        title='Class distribution by split',
    )
    ax.set(xlabel='Risk class', ylabel='Observations')
    ax.figure.tight_layout()
    ax.figure.savefig(results_dir / 'class_distribution.png', dpi=150)
    plt.close(ax.figure)

    # Plot two years of simulated demand and available stock for one category.
    ax = raw[raw.category == CATEGORIES[0]].tail(104).plot(
        x='week',
        y=['demand', 'stock'],
        figsize=(8, 4),
        title='Example product: weekly demand and stock',
    )
    ax.set(ylabel='Units', xlabel='Week')
    ax.figure.tight_layout()
    ax.figure.savefig(results_dir / 'demand_stock.png', dpi=150)
    plt.close(ax.figure)

    # 4.3 Define the three machine learning models
    # Logistic regression: linear decision boundaries with ElasticNet
    # regularization (a combination of L1 and L2 penalties).
    # SVM: an RBF kernel allows nonlinear decision boundaries.
    # Random forest: averages predictions from multiple decision trees.
    # Scaling is part of the first two pipelines, so it is fitted on training
    # data only. Decision trees do not require standardized input features.
    models = {
        'Logistic Regression': make_pipeline(
            StandardScaler(),
            LogisticRegression(
                solver='saga',
                penalty='elasticnet',
                l1_ratio=0.5,
                max_iter=5000,
                random_state=SEED,
            ),
        ),
        'RBF SVM': make_pipeline(
            StandardScaler(),
            SVC(kernel='rbf', probability=True, random_state=SEED),
        ),
        'Random Forest': RandomForestClassifier(
            n_estimators=100,
            max_depth=8,
            random_state=SEED,
        ),
    }

    # 4.4 Basic hyperparameter tuning
    # C controls inverse regularization strength for logistic regression/SVM.
    # max_depth limits how complex each random forest tree can become.
    # Select the setting with the highest validation macro F1 (each class
    # receives equal weight), without using the test set for selection.
    tuning = []

    for name, base in list(models.items()):
        param = {
            'Logistic Regression': 'logisticregression__C',
            'RBF SVM': 'svc__C',
            'Random Forest': 'max_depth',
        }[name]
        values = [4, 8, 12] if name == 'Random Forest' else [0.1, 1, 10]
        best = -1

        for value in values:
            # Clone the original estimator for an independent training run.
            candidate = clone(base).set_params(**{param: value})
            candidate.fit(train[features], train.risk_class)

            # Argmax selects the most probable class (MAP prediction).
            score = f1_score(
                val.risk_class,
                candidate.predict_proba(val[features]).argmax(axis=1),
                average='macro',
            )
            tuning.append({
                'model': name,
                'parameter': param,
                'value': value,
                'validation_macro_f1': score,
            })

            if score > best:
                best = score
                models[name] = candidate

    pd.DataFrame(tuning).to_csv(
        results_dir / 'validation_tuning.csv', index=False
    )

    # 4.5 Construct the default asymmetric cost matrix
    loss = make_loss_matrix()
    pd.DataFrame(loss, index=CLASSES, columns=CLASSES).to_csv(
        results_dir / 'loss_matrix.csv', index_label='predicted_class'
    )
    print('\nLoss matrix (predicted rows, actual columns):\n', loss)

    rows, sensitivity, test_predictions = [], [], []

    # 4.6 Training-prior baseline (no input features)
    # Estimate class probabilities from training frequencies alone.
    # MAP selects the most common class; Bayes Risk selects the constant
    # class with the lowest expected loss under these same probabilities.
    prior = train.risk_class.value_counts(normalize=True).reindex(CLASSES).to_numpy()

    for split_name, split in [('Validation', val), ('Test', test)]:
        y = split.risk_class.to_numpy()

        for rule, decision in [
            ('MAP', prior.argmax()),
            ('Bayes Risk', (prior @ loss.T).argmin()),
        ]:
            pred = np.full(len(y), decision)
            rows.append({
                'model': 'Training prior baseline',
                'split': split_name,
                'rule': rule,
                'accuracy': accuracy_score(y, pred),
                'macro_f1': f1_score(y, pred, average='macro'),
                'critical_recall': recall_score(y == 0, pred == 0, zero_division=0),
                'mean_penalty': loss[pred, y].mean(),
            })

    # 4.7 Compare MAP and Minimum Expected Bayes Risk for all three models
    # Each column in the figure is one model; each row is one decision rule.
    fig, axes = plt.subplots(2, 3, figsize=(12, 8), constrained_layout=True)

    for col, (name, model) in enumerate(models.items()):
        # Refit the selected model on training data only.
        model.fit(train[features], train['risk_class'])
        assert np.array_equal(model.classes_, CLASSES)

        for split_name, split in [('Validation', val), ('Test', test)]:
            y = split['risk_class'].to_numpy()
            p = model.predict_proba(split[features])

            # p has shape (number of samples, 5 classes).
            # MAP: choose the class with the maximum estimated probability.
            # Bayes Risk: R(i | x) = sum_j loss[i, j] * P(j | x).
            # Multiplying p by loss.T computes all five expected losses for
            # each sample. Argmin selects the prediction with minimum risk.
            predictions = {
                'MAP': CLASSES[p.argmax(axis=1)],
                'Bayes Risk': CLASSES[(p @ loss.T).argmin(axis=1)],
            }

            if split_name == 'Test':
                # 4.8 Penalty sensitivity experiment
                # Keep model probabilities fixed and vary the penalty weight.
                # A weight of 1 gives symmetric squared-error penalties.
                # Compare rules under each scenario and also retain a fixed
                # weight-3 cost for comparisons across different scenarios.
                for weight in [1, 2, 3, 5, 10]:
                    scenario = make_loss_matrix(weight)
                    pred = (p @ scenario.T).argmin(axis=1)
                    sensitivity.append({
                        'model': name,
                        'shortage_weight': weight,
                        'accuracy': accuracy_score(y, pred),
                        'critical_recall': recall_score(
                            y == 0, pred == 0, zero_division=0
                        ),
                        'fixed_weight3_cost': loss[pred, y].mean(),
                        'scenario_bayes_cost': scenario[pred, y].mean(),
                        'scenario_map_cost': scenario[predictions['MAP'], y].mean(),
                    })

                # Save individual predictions and class probabilities so the
                # decision rules can be inspected or reproduced later.
                for i, (_, record) in enumerate(split.iterrows()):
                    test_predictions.append({
                        'model': name,
                        'week': record.week,
                        'category': record.category,
                        'actual': y[i],
                        'MAP': predictions['MAP'][i],
                        'Bayes_Risk': predictions['Bayes Risk'][i],
                        **{f'p{k}': p[i, k] for k in CLASSES},
                    })

            # 4.9 Evaluate both decision rules
            # Accuracy: fraction of correct predictions.
            # Macro F1: mean F1 across the five classes, equally weighted.
            # Critical recall: fraction of actual class-0 cases detected.
            # Mean penalty: realized average loss, using the true labels.
            for row, (rule, pred) in enumerate(predictions.items()):
                rows.append({
                    'model': name,
                    'split': split_name,
                    'rule': rule,
                    'accuracy': accuracy_score(y, pred),
                    'macro_f1': f1_score(
                        y, pred, labels=CLASSES, average='macro', zero_division=0
                    ),
                    'critical_recall': recall_score(y == 0, pred == 0, zero_division=0),
                    'mean_penalty': loss[pred, y].mean(),
                })

                # Confusion matrices reveal which classes are confused, not
                # just how often a classifier makes an error overall.
                if split_name == 'Test':
                    ConfusionMatrixDisplay.from_predictions(
                        y,
                        pred,
                        labels=CLASSES,
                        ax=axes[row, col],
                        colorbar=False,
                        cmap='Blues',
                    )
                    axes[row, col].set_title(f'{name}\n{rule}')

    # 4.10 Save metrics, confusion matrices, and operational cost comparison
    metrics = pd.DataFrame(rows)
    metrics.to_csv(results_dir / 'metrics.csv', index=False)
    fig.savefig(results_dir / 'confusion_matrices.png', dpi=140)
    plt.close(fig)

    test_metrics = metrics[
        (metrics.split == 'Test') & (metrics.model != 'Training prior baseline')
    ]
    ax = test_metrics.pivot(
        index='model', columns='rule', values='mean_penalty'
    ).plot.bar(
        rot=0,
        figsize=(8, 4),
        ylabel='Mean simulated penalty',
        title='Test operational cost',
    )
    ax.figure.tight_layout()
    ax.figure.savefig(results_dir / 'cost_comparison.png', dpi=140)
    plt.close(ax.figure)

    pd.DataFrame(test_predictions).to_csv(
        results_dir / 'test_predictions.csv', index=False
    )

    # Plot how the shortage penalty weight affects accuracy and class-0 recall.
    sensitivity = pd.DataFrame(sensitivity)
    sensitivity.to_csv(results_dir / 'sensitivity.csv', index=False)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), constrained_layout=True)

    for name, group in sensitivity.groupby('model'):
        axes[0].plot(group.shortage_weight, group.accuracy, marker='o', label=name)
        axes[1].plot(
            group.shortage_weight, group.critical_recall, marker='o', label=name
        )

    for ax, title in zip(axes, ['Overall accuracy', 'Critical-shortage recall']):
        ax.set(xlabel='Shortage penalty weight', ylabel=title, ylim=(0, 1))
        ax.legend(fontsize=8)

    fig.savefig(results_dir / 'sensitivity.png', dpi=150)
    plt.close(fig)

    # 4.11 Random forest feature importance
    # Impurity-based importance measures how much the trees use each feature
    # to reduce class impurity. It does not establish a causal relationship.
    importance = pd.Series(
        models['Random Forest'].feature_importances_, index=features
    ).sort_values()
    importance.to_csv(results_dir / 'feature_importance.csv', header=['importance'])
    ax = importance.plot.barh(figsize=(7, 4), title='Random forest feature importance')
    ax.set_xlabel('Impurity-based importance')
    ax.figure.tight_layout()
    ax.figure.savefig(results_dir / 'feature_importance.png', dpi=150)
    plt.close(ax.figure)

    # Display the final numerical results and the location of generated files.
    print('\nResults:\n', metrics.round(4).to_string(index=False))
    print('\nSaved datasets and results in', ROOT)


# Execute the complete experiment when this file is run directly.
if __name__ == '__main__':
    main()
