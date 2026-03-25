#!/usr/bin/env python3
"""Generate an extended Kaggle-style notebook with visual charts."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List


def latest_metrics_file() -> Path:
    candidates = sorted(Path("outputs").glob("metrics_competitive_*.json"))
    if candidates:
        return max(candidates, key=lambda p: p.stat().st_mtime)

    fallback = Path("downloads/zillow_submission_competitive_metrics.json")
    if fallback.exists():
        return fallback

    raise FileNotFoundError(
        "No competitive metrics file found in outputs/ or downloads/."
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate a visual Kaggle-style .ipynb report.")
    parser.add_argument("--metrics", type=Path, default=None, help="Path to metrics json file.")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("Zillow_Kaggle_Style_Documentation.ipynb"),
        help="Output notebook path.",
    )
    return parser.parse_args()


def md_cell(text: str) -> Dict:
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": [line + ("\n" if not line.endswith("\n") else "") for line in text.splitlines()],
    }


def code_cell(text: str) -> Dict:
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [line + ("\n" if not line.endswith("\n") else "") for line in text.splitlines()],
    }


def build_notebook(metrics_path: Path) -> Dict:
    metrics_literal = str(metrics_path).replace("\\", "\\\\").replace("'", "\\'")

    cells: List[Dict] = []
    cells.append(
        md_cell(
            "# Zillow Prize: Extended Kaggle-Style Notebook\n\n"
            "Dieses Notebook ist die ausfuehrliche Version der Doku mit Visualisierungen "
            "fuer Modellqualitaet, Feature-Gewichte und Pipeline-Flow."
        )
    )

    cells.append(
        code_cell(
            "from pathlib import Path\n"
            "import json\n"
            "from datetime import datetime\n"
            "import matplotlib.pyplot as plt\n"
            "\n"
            "plt.style.use('seaborn-v0_8-whitegrid')\n"
            "plt.rcParams['figure.figsize'] = (10, 4)\n"
            "plt.rcParams['axes.titlesize'] = 13\n"
            "plt.rcParams['axes.labelsize'] = 11\n"
            "\n"
            "def latest_metrics_file():\n"
            "    candidates = sorted(Path('outputs').glob('metrics_competitive_*.json'))\n"
            "    if candidates:\n"
            "        return max(candidates, key=lambda p: p.stat().st_mtime)\n"
            "    fallback = Path('downloads/zillow_submission_competitive_metrics.json')\n"
            "    if fallback.exists():\n"
            "        return fallback\n"
            "    raise FileNotFoundError('No competitive metrics file found in outputs/ or downloads/.')\n"
            "\n"
            f"preferred = Path('{metrics_literal}')\n"
            "metrics_path = preferred if preferred.exists() else latest_metrics_file()\n"
            "metrics = json.loads(metrics_path.read_text(encoding='utf-8'))\n"
            "y16 = metrics['year_2016']\n"
            "y17 = metrics['year_2017']\n"
            "created_raw = metrics.get('created_utc', 'unknown')\n"
            "try:\n"
            "    created_display = datetime.strptime(created_raw, '%Y%m%d_%H%M%S').strftime('%Y-%m-%d %H:%M:%S UTC')\n"
            "except ValueError:\n"
            "    created_display = created_raw\n"
            "\n"
            "print('Metrics source :', metrics_path)\n"
            "print('Method         :', metrics.get('method', 'unknown'))\n"
            "print('Created        :', created_display)\n"
        )
    )

    cells.append(
        md_cell(
            "## 1) Ziel und Datengrundlage\n\n"
            "- Ziel: Vorhersage von `logerror` fuer `201610`, `201611`, `201612`, `201710`, `201711`, `201712`\n"
            "- Daten: `train_2016_v2.csv`, `train_2017.csv`, `properties_2016.csv`, `properties_2017.csv`, `sample_submission.csv`\n"
            "- Validierung: deterministic Holdout nach `parcelid` mit MAE als Metrik"
        )
    )

    cells.append(
        code_cell(
            "labels = ['2016 Baseline', '2016 Tuned', '2017 Baseline', '2017 Tuned']\n"
            "values = [\n"
            "    y16['holdout_baseline_mae'],\n"
            "    y16['holdout_tuned_mae'],\n"
            "    y17['holdout_baseline_mae'],\n"
            "    y17['holdout_tuned_mae'],\n"
            "]\n"
            "colors = ['#cb5f2a', '#eb8e4d', '#2b7f9e', '#45a9c9']\n"
            "\n"
            "fig, ax = plt.subplots(figsize=(10, 4))\n"
            "bars = ax.bar(labels, values, color=colors)\n"
            "ax.set_title('Holdout MAE Comparison')\n"
            "ax.set_ylabel('MAE (lower is better)')\n"
            "ax.set_ylim(min(values) * 0.995, max(values) * 1.005)\n"
            "for bar, v in zip(bars, values):\n"
            "    ax.text(bar.get_x() + bar.get_width()/2, v, f'{v:.6f}', ha='center', va='bottom', fontsize=9)\n"
            "plt.xticks(rotation=10)\n"
            "plt.show()\n"
            "\n"
            "gain16 = y16['holdout_baseline_mae'] - y16['holdout_tuned_mae']\n"
            "gain17 = y17['holdout_baseline_mae'] - y17['holdout_tuned_mae']\n"
            "print(f'2016 gain: {gain16:.6f} ({(gain16 / y16[\"holdout_baseline_mae\"]) * 100:.3f}%)')\n"
            "print(f'2017 gain: {gain17:.6f} ({(gain17 / y17[\"holdout_baseline_mae\"]) * 100:.3f}%)')\n"
        )
    )

    cells.append(
        code_cell(
            "fig, ax = plt.subplots(figsize=(8, 3.8))\n"
            "labels = ['Train rows 2016', 'Train rows 2017']\n"
            "values = [y16['rows'], y17['rows']]\n"
            "ax.barh(labels, values, color=['#cb5f2a', '#2b7f9e'])\n"
            "ax.set_title('Training Data Volume')\n"
            "ax.set_xlabel('Rows')\n"
            "for i, v in enumerate(values):\n"
            "    ax.text(v, i, f' {v}', va='center', fontsize=9)\n"
            "plt.show()\n"
            "\n"
            "print('Parcel count 2016:', y16['parcel_count'])\n"
            "print('Parcel count 2017:', y17['parcel_count'])\n"
        )
    )

    cells.append(
        code_cell(
            "def plot_sorted_barh(data, title, color, top_n=None, value_fmt='{:.4f}'):\n"
            "    items = sorted(data.items(), key=lambda x: x[1], reverse=True)\n"
            "    if top_n is not None:\n"
            "        items = items[:top_n]\n"
            "    labels = [k for k, _ in items][::-1]\n"
            "    values = [v for _, v in items][::-1]\n"
            "\n"
            "    fig, ax = plt.subplots(figsize=(10, max(3.5, 0.36 * len(labels))))\n"
            "    bars = ax.barh(labels, values, color=color)\n"
            "    ax.set_title(title)\n"
            "    ax.set_xlabel('Value')\n"
            "    for bar, v in zip(bars, values):\n"
            "        ax.text(v, bar.get_y() + bar.get_height()/2, ' ' + value_fmt.format(v), va='center', fontsize=8)\n"
            "    plt.show()\n"
        )
    )

    cells.append(
        code_cell(
            "plot_sorted_barh(\n"
            "    y16['feature_weights'],\n"
            "    'Feature Weights 2016',\n"
            "    color='#cb5f2a',\n"
            "    top_n=None,\n"
            "    value_fmt='{:.4f}'\n"
            ")"
        )
    )

    cells.append(
        code_cell(
            "plot_sorted_barh(\n"
            "    y17['feature_weights'],\n"
            "    'Feature Weights 2017',\n"
            "    color='#2b7f9e',\n"
            "    top_n=None,\n"
            "    value_fmt='{:.4f}'\n"
            ")"
        )
    )

    cells.append(
        code_cell(
            "plot_sorted_barh(\n"
            "    y16['feature_improvement'],\n"
            "    'Feature Improvement on Holdout (2016, Top 10)',\n"
            "    color='#eb8e4d',\n"
            "    top_n=10,\n"
            "    value_fmt='{:.6f}'\n"
            ")"
        )
    )

    cells.append(
        code_cell(
            "plot_sorted_barh(\n"
            "    y17['feature_improvement'],\n"
            "    'Feature Improvement on Holdout (2017, Top 10)',\n"
            "    color='#45a9c9',\n"
            "    top_n=10,\n"
            "    value_fmt='{:.6f}'\n"
            ")"
        )
    )

    cells.append(
        md_cell(
            "## 2) Pipeline-Flow\n\n"
            "1. Train + Property-Dateien pro Jahr laden\n"
            "2. Features aus Rohdaten ableiten (Bins, Geo, Interaktionen)\n"
            "3. Holdout-Tuning der Feature-Kombination und Shrinkage-Parameter\n"
            "4. Finale Modelle auf vollem Jahrgang fitten\n"
            "5. Submission fuer alle `ParcelId` erzeugen"
        )
    )

    cells.append(
        code_cell(
            "print('Active features 2016:')\n"
            "print(', '.join(y16['active_features']))\n"
            "print()\n"
            "print('Active features 2017:')\n"
            "print(', '.join(y17['active_features']))\n"
            "print()\n"
            "print('Repro command:')\n"
            "print('python3 zillow_competitive_submission.py --data-dir input --output-dir outputs --holdout-ratio 0.2')\n"
        )
    )

    cells.append(
        md_cell(
            "## 3) Artefakte\n\n"
            "- `outputs/submission_competitive_*.csv`\n"
            "- `outputs/metrics_competitive_*.json`\n"
            "- `downloads/zillow_submission_competitive.csv`\n"
            "- `docs/zillow_kaggle_report.html`\n\n"
            "Notebook-Generator:\n"
            "```bash\n"
            "python3 generate_kaggle_notebook.py\n"
            "```"
        )
    )

    return {
        "cells": cells,
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {"name": "python", "version": "3"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }


def main() -> None:
    args = parse_args()
    metrics_path = args.metrics or latest_metrics_file()

    notebook = build_notebook(metrics_path)
    args.output.write_text(json.dumps(notebook, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"notebook written to: {args.output}")


if __name__ == "__main__":
    main()
