# Zillow Prize: Reproducible Data-Science Baseline

## English

### 1. Research Objective
This repository implements a reproducible baseline for the **Zillow Prize** task: predicting transaction-level `logerror`.
The generated Kaggle submission covers the six required columns:
- `201610`, `201611`, `201612`, `201710`, `201711`, `201712`

### 2. Data Sources
Expected local input files in `input/`:
- `train_2016_v2.csv`
- `train_2017.csv`
- `properties_2016.csv`
- `properties_2017.csv`
- `sample_submission.csv`

### 3. Modeling Approach
Primary pipeline: `zillow_competitive_submission.py`

Methodological components:
- year-specific modeling (separate models for 2016 and 2017)
- group-based target encoding over property attributes
- shrinkage regularization for low-frequency groups
- deterministic holdout split by `parcelid`
- MAE-driven feature-weight tuning
- blended prediction from group signal and parcel-history signal

### 4. Validation Protocol
- Metric: **MAE** (consistent with Zillow/Kaggle leaderboard objective)
- Holdout design: deterministic split on `parcelid` (`--holdout-ratio`, default `0.2`)
- Tuning criterion: MAE reduction from baseline (global mean) to tuned model

### 5. Latest Holdout Results
Source: `outputs/metrics_competitive_20260324_222359.json`

- 2016 baseline MAE: `0.0602629632`
- 2016 tuned MAE: `0.0600217213`
- 2016 absolute improvement: `0.0002412419` (`0.4003%`)

- 2017 baseline MAE: `0.0625636286`
- 2017 tuned MAE: `0.0623318105`
- 2017 absolute improvement: `0.0002318181` (`0.3705%`)

### 6. Reproducibility
Environment setup:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Run pipeline:

```bash
python3 zillow_competitive_submission.py --data-dir input --output-dir outputs --holdout-ratio 0.2
```

Generate extended reports:

```bash
python3 generate_kaggle_html_report.py
python3 generate_kaggle_notebook.py
```

### 7. Repository Structure
- `zillow_competitive_submission.py`: main competitive pipeline
- `zillow_tournament_pipeline.py`: alternative pipeline variant
- `zillow_tournament_offline.py`: offline fallback workflow
- `generate_kaggle_html_report.py`: visual HTML report generator
- `generate_kaggle_notebook.py`: visual notebook report generator
- `docs/zillow_kaggle_report.html`: generated HTML documentation
- `Zillow_Kaggle_Style_Documentation.ipynb`: generated notebook documentation

### 8. Output Artifacts
Typical outputs:
- `outputs/submission_competitive_*.csv`
- `outputs/metrics_competitive_*.json`
- optional convenience copies in `downloads/`

### 9. Limitations & Future Work
| Area | Current Limitation | Future Work |
|---|---|---|
| Validation design | Single deterministic holdout split may under-estimate variance across folds. | Add K-fold and repeated holdout evaluation; report confidence intervals. |
| Modeling family | Current approach is target-encoding + blending, without gradient boosting or neural baselines. | Benchmark LightGBM/CatBoost/XGBoost and compare MAE + stability. |
| Temporal dynamics | Month-level seasonality is not modeled explicitly in a time-aware framework. | Add temporal features and rolling/forward-validation strategy. |
| Uncertainty | Point predictions only; no calibrated prediction intervals. | Add quantile models or conformal prediction for interval estimates. |
| Feature governance | Limited error analysis by subgroup/geography. | Add subgroup diagnostics (ZIP/city/landuse) and residual dashboards. |
| Reproducibility metadata | Outputs are reproducible but experiment tracking is lightweight. | Add run registry (config hash, seed, metrics, artifact lineage). |

### 10. Notes on Versioning
- Large raw datasets and generated large files are intentionally excluded via `.gitignore`.
- Core experimental artifacts (metrics JSON + report outputs) remain script-reproducible.

---

## Deutsch

### 1. Forschungsziel
Dieses Repository implementiert eine reproduzierbare Baseline fuer die **Zillow Prize** Aufgabe: Vorhersage von `logerror` auf Transaktionsebene.
Die Kaggle-Abgabe umfasst die sechs Zielspalten:
- `201610`, `201611`, `201612`, `201710`, `201711`, `201712`

### 2. Datenbasis
Erwartete lokale Eingabedateien in `input/`:
- `train_2016_v2.csv`
- `train_2017.csv`
- `properties_2016.csv`
- `properties_2017.csv`
- `sample_submission.csv`

### 3. Modellansatz
Hauptpipeline: `zillow_competitive_submission.py`

Methodische Bausteine:
- jahresspezifische Modellierung (getrennt fuer 2016 und 2017)
- gruppenbasiertes Target-Encoding auf Property-Merkmalen
- Shrinkage-Regularisierung fuer kleine Gruppen
- deterministischer Holdout-Split ueber `parcelid`
- MAE-basiertes Tuning der Featuregewichte
- Blend aus Gruppensignal und Parcel-Historie

### 4. Validierungsprotokoll
- Metrik: **MAE** (konsistent zur Zillow/Kaggle-Zielmetrik)
- Holdout-Design: deterministischer Split ueber `parcelid` (`--holdout-ratio`, Standard `0.2`)
- Tuning-Kriterium: MAE-Reduktion vom Baseline-Modell (globaler Mittelwert) zum getunten Modell

### 5. Aktuelle Holdout-Ergebnisse
Quelle: `outputs/metrics_competitive_20260324_222359.json`

- 2016 Baseline MAE: `0.0602629632`
- 2016 Tuned MAE: `0.0600217213`
- 2016 absolute Verbesserung: `0.0002412419` (`0.4003%`)

- 2017 Baseline MAE: `0.0625636286`
- 2017 Tuned MAE: `0.0623318105`
- 2017 absolute Verbesserung: `0.0002318181` (`0.3705%`)

### 6. Reproduzierbarkeit
Umgebung aufsetzen:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Pipeline ausfuehren:

```bash
python3 zillow_competitive_submission.py --data-dir input --output-dir outputs --holdout-ratio 0.2
```

Erweiterte Reports erzeugen:

```bash
python3 generate_kaggle_html_report.py
python3 generate_kaggle_notebook.py
```

### 7. Projektstruktur
- `zillow_competitive_submission.py`: zentrale Competitive-Pipeline
- `zillow_tournament_pipeline.py`: alternative Pipeline-Variante
- `zillow_tournament_offline.py`: Offline-Fallback
- `generate_kaggle_html_report.py`: Generator fuer visuelle HTML-Doku
- `generate_kaggle_notebook.py`: Generator fuer visuelle Notebook-Doku
- `docs/zillow_kaggle_report.html`: generierte HTML-Dokumentation
- `Zillow_Kaggle_Style_Documentation.ipynb`: generierte Notebook-Dokumentation

### 8. Ergebnisartefakte
Typische Outputs:
- `outputs/submission_competitive_*.csv`
- `outputs/metrics_competitive_*.json`
- optionale Kopien in `downloads/`

### 9. Limitationen & Weiterentwicklung
| Bereich | Aktuelle Limitation | Weiterentwicklung |
|---|---|---|
| Validierungsdesign | Ein einzelner deterministischer Holdout-Split kann die Ergebnisvarianz unterschaetzen. | K-fold und wiederholte Holdouts ergaenzen; Konfidenzintervalle berichten. |
| Modellfamilie | Aktuell Target-Encoding + Blending, ohne Gradient-Boosting- oder Neural-Baselines. | LightGBM/CatBoost/XGBoost benchmarken und MAE + Stabilitaet vergleichen. |
| Zeitdynamik | Monatliche Saisonalitaet wird nicht explizit zeitbewusst modelliert. | Zeitfeatures erweitern und Rolling-/Forward-Validation einsetzen. |
| Unsicherheit | Nur Punktprognosen; keine kalibrierten Prognoseintervalle. | Quantilmodelle oder Conformal Prediction fuer Intervalle ergaenzen. |
| Feature-Governance | Begrenzte Fehleranalyse nach Teilgruppen/Regionen. | Subgruppen-Diagnostik (ZIP/City/Landuse) und Residual-Dashboards aufbauen. |
| Reproduzierbarkeits-Metadaten | Reproduzierbar, aber leichtgewichtiges Experiment-Tracking. | Run-Registry mit Konfig-Hash, Seed, Metriken und Artefakt-Linie einfuehren. |

### 10. Hinweise zur Versionierung
- Grosse Rohdaten und grosse generierte Dateien sind bewusst in `.gitignore` ausgeschlossen.
- Zentrale Experimentartefakte (Metrics-JSON + Reports) sind per Skript reproduzierbar.
