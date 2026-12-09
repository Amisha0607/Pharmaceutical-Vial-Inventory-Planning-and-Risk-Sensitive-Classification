"""Create an offline HTML dashboard from the experiment's CSV outputs.

Run main.py first to generate or refresh those outputs. No web server or
additional Python packages are needed to build or open the dashboard.
"""

import csv
import json
from pathlib import Path

DASHBOARD_DIR = Path(__file__).resolve().parent
ROOT = DASHBOARD_DIR.parent


def read_csv(relative_path):
    """Read an experiment table, converting numeric values to numbers."""
    with (ROOT / relative_path).open(newline='', encoding='utf-8') as file:
        records = list(csv.DictReader(file))

    for record in records:
        for key, value in record.items():
            if value == "":
                record[key] = None
                continue
            try:
                record[key] = float(value)
            except (ValueError, TypeError):
                pass

    return records


def main():
    # Load the existing experiment outputs rather than retraining in the UI.
    files = {
        'raw': 'data/synthetic_inventory.csv',
        'features': 'data/ml_dataset.csv',
        'metrics': 'results/metrics.csv',
        'predictions': 'results/test_predictions.csv',
        'tuning': 'results/validation_tuning.csv',
        'importance': 'results/feature_importance.csv',
        'forecast_metrics': 'results/forecast_metrics.csv',
        'forecast_backtest': 'results/forecast_backtest.csv',
    }
    data = {name: read_csv(path) for name, path in files.items()}
    # Calendar rollups are calculated from apportioned daily planning data.
    import pandas as pd
    planning = pd.read_csv(ROOT / 'data/planning_daily.csv', parse_dates=['date'])
    planning['year'] = planning.date.dt.year
    planning['month'] = planning.date.dt.month
    fields = ['demand', 'stock', 'fulfilled', 'unmet', 'excess', 'planned_shipments']
    monthly = planning.groupby(['year', 'month', 'category', 'status'])[fields].sum(min_count=1).reset_index()
    monthly.to_csv(ROOT / 'data/planning_monthly.csv', index=False)
    data['planning'] = json.loads(monthly.to_json(orient='records'))
    # Include the exact source CSV for the offline raw-data download.
    data['raw_csv'] = (ROOT / files['raw']).read_text(encoding='utf-8')

    # Embed the data directly so dashboard.html works even when opened offline.
    template = (DASHBOARD_DIR / 'dashboard_template.html').read_text(encoding='utf-8')
    payload = json.dumps(data, allow_nan=False).replace('</', '<\\/')
    output = DASHBOARD_DIR / 'dashboard.html'
    html = template.replace('__EXPERIMENT_DATA__', payload)
    output.write_text(html, encoding='utf-8')
    # Both entry points always contain the same complete dashboard.
    (DASHBOARD_DIR / 'index.html').write_text(html, encoding='utf-8')
    print(f'Dashboard created: {output}')


if __name__ == '__main__':
    main()
