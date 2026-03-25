# Zillow Prize: Exploration + Competitive Submission (Kaggle-Style Doku)

## 1. Schnellstart

Pipeline ausfuehren:

```bash
python3 zillow_competitive_submission.py --data-dir input --output-dir outputs --holdout-ratio 0.2
```

Visuelle HTML-Doku mit Grafiken erzeugen:

```bash
python3 generate_kaggle_html_report.py
```

Visuelle Notebook-Doku (Kaggle-Style) erzeugen:

```bash
python3 generate_kaggle_notebook.py
```

Report-Datei:
- `docs/zillow_kaggle_report.html`
- `Zillow_Kaggle_Style_Documentation.ipynb`

## 2. Ziel

Vorhersage von `logerror` fuer die 6 Kaggle-Monatsspalten:
- `201610`, `201611`, `201612`, `201710`, `201711`, `201712`

## 3. Datengrundlage

Verwendete Dateien aus `input/`:
- `train_2016_v2.csv`
- `train_2017.csv`
- `properties_2016.csv`
- `properties_2017.csv`
- `sample_submission.csv`

## 4. Bereinigte Projektfehler

- Falsche Dateipfade (`Input/...` bzw. Root statt `input/...`)
- Falsch geladene Datei fuer 2017-Properties
- Reihenfolgefehler in Notebook-Zellen (`df` vor Definition verwendet)
- Veraltete Seaborn-Aufrufe modernisiert

## 5. Modellidee

Target-Encoding-Ensemble ueber Property-Gruppen:
- `zip`, `city`, `county`, `landuse`
- `bed`, `bath`, `room`
- `yearbuilt_dec`, `sqft_bin`, `lot_bin`, `tax_bin`
- Geo-Cluster und Kombi-Features (`geo`, `zip_landuse`, `bed_bath`, ...)

Vorhersage-Logik:
1. Gruppen-basierte Prediction (gewichtete, geschrumpfte Encoding-Signale)
2. Parcel-Historie mit eigenem Shrinkage
3. Blend aus Gruppen- und Parcel-Signal

## 6. Validierung

- Deterministischer Holdout-Split ueber `parcelid` (Standard: 20%)
- Metrik: MAE (Kaggle-konform)
- Automatische Wahl aktiver Features nach Holdout-Verbesserung

## 7. Ergebnis (letzter Lauf)

Quelle: `outputs/metrics_competitive_20260324_222359.json`

### 2016
- Holdout Baseline MAE: `0.060262963196102005`
- Holdout Tuned MAE: `0.06002172130008212`
- Verbesserung: `0.00024124189601988436` (~`0.400%`)

### 2017
- Holdout Baseline MAE: `0.06256362856795576`
- Holdout Tuned MAE: `0.062331810505073505`
- Verbesserung: `0.00023181806288225445` (~`0.371%`)

## 8. Finale Artefakte

- `outputs/submission_competitive_*.csv`
- `outputs/metrics_competitive_*.json`
- `downloads/zillow_submission_competitive.csv`
- `downloads/zillow_submission_competitive_metrics.json`
- `docs/zillow_kaggle_report.html`
- `Zillow_Kaggle_Style_Documentation.ipynb`

## 9. Warum die HTML-Doku zusaetzlich?

Die Markdown-Doku ist kompakt.  
Die HTML-Version ist deutlich ausfuehrlicher und zeigt:
- Vergleichsdiagramme fuer MAE
- Feature-Weight-Balken je Jahr
- Feature-Improvement-Balken
- Pipeline-Flow und Reproduzierbarkeit in einem Report
