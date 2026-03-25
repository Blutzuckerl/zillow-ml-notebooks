#!/usr/bin/env python3
"""Build a detailed Kaggle-style HTML report for the Zillow project."""

from __future__ import annotations

import argparse
import html
import json
from datetime import datetime
from pathlib import Path
from typing import Dict, Tuple


def latest_metrics_file() -> Path:
    candidates = sorted(Path("outputs").glob("metrics_competitive_*.json"))
    if candidates:
        return max(candidates, key=lambda p: p.stat().st_mtime)

    fallback = Path("downloads/zillow_submission_competitive_metrics.json")
    if fallback.exists():
        return fallback

    raise FileNotFoundError(
        "No competitive metrics file found. Expected outputs/metrics_competitive_*.json "
        "or downloads/zillow_submission_competitive_metrics.json"
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate a visual Zillow HTML documentation page.")
    parser.add_argument("--metrics", type=Path, default=None, help="Path to metrics json file.")
    parser.add_argument("--output", type=Path, default=Path("docs/zillow_kaggle_report.html"), help="Output html path.")
    return parser.parse_args()


def read_metrics(path: Path) -> Dict:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def fmt_num(value: float, digits: int = 6) -> str:
    return f"{value:.{digits}f}"


def parse_stamp(stamp: str) -> str:
    try:
        dt = datetime.strptime(stamp, "%Y%m%d_%H%M%S")
        return dt.strftime("%Y-%m-%d %H:%M:%S UTC")
    except ValueError:
        return stamp


def make_weight_rows(weights: Dict[str, float], accent: str) -> str:
    if not weights:
        return "<p>No weights available.</p>"

    max_weight = max(weights.values()) or 1.0
    ordered = sorted(weights.items(), key=lambda x: x[1], reverse=True)
    rows = []
    for feat, weight in ordered:
        width = (weight / max_weight) * 100.0
        rows.append(
            "<div class='bar-row'>"
            f"<div class='bar-label'>{html.escape(feat)}</div>"
            f"<div class='bar-track'><div class='bar-fill {accent}' style='width:{width:.2f}%'></div></div>"
            f"<div class='bar-value'>{weight:.4f}</div>"
            "</div>"
        )
    return "\n".join(rows)


def make_improvement_rows(improvements: Dict[str, float], accent: str, top_n: int = 10) -> str:
    if not improvements:
        return "<p>No feature improvements available.</p>"

    ordered = sorted(improvements.items(), key=lambda x: x[1], reverse=True)[:top_n]
    max_imp = max(value for _, value in ordered) or 1.0
    rows = []
    for feat, value in ordered:
        width = (value / max_imp) * 100.0 if max_imp > 0 else 0.0
        rows.append(
            "<div class='bar-row'>"
            f"<div class='bar-label'>{html.escape(feat)}</div>"
            f"<div class='bar-track'><div class='bar-fill {accent}' style='width:{width:.2f}%'></div></div>"
            f"<div class='bar-value'>{value:.6f}</div>"
            "</div>"
        )
    return "\n".join(rows)


def mae_block(title: str, baseline: float, tuned: float, accent: str) -> str:
    improvement = baseline - tuned
    rel = (improvement / baseline) * 100.0 if baseline else 0.0
    return (
        "<div class='metric-card'>"
        f"<h4>{html.escape(title)}</h4>"
        f"<p><strong>Baseline MAE:</strong> {fmt_num(baseline, 6)}</p>"
        f"<p><strong>Tuned MAE:</strong> {fmt_num(tuned, 6)}</p>"
        f"<p class='{accent}'><strong>Gain:</strong> {improvement:.6f} ({rel:.3f}%)</p>"
        "</div>"
    )


def mae_compare_rows(year16: Dict, year17: Dict) -> str:
    values = [
        ("2016 Baseline", year16["holdout_baseline_mae"], "tone-a"),
        ("2016 Tuned", year16["holdout_tuned_mae"], "tone-b"),
        ("2017 Baseline", year17["holdout_baseline_mae"], "tone-c"),
        ("2017 Tuned", year17["holdout_tuned_mae"], "tone-d"),
    ]
    max_v = max(v for _, v, _ in values) or 1.0
    rows = []
    for label, value, tone in values:
        width = (value / max_v) * 100.0
        rows.append(
            "<div class='bar-row'>"
            f"<div class='bar-label'>{label}</div>"
            f"<div class='bar-track'><div class='bar-fill {tone}' style='width:{width:.2f}%'></div></div>"
            f"<div class='bar-value'>{value:.6f}</div>"
            "</div>"
        )
    return "\n".join(rows)


def dataset_rows(year16: Dict, year17: Dict) -> str:
    max_rows = max(year16["rows"], year17["rows"]) or 1
    y16w = (year16["rows"] / max_rows) * 100.0
    y17w = (year17["rows"] / max_rows) * 100.0
    return (
        "<div class='bar-row'>"
        "<div class='bar-label'>Train rows 2016</div>"
        f"<div class='bar-track'><div class='bar-fill tone-a' style='width:{y16w:.2f}%'></div></div>"
        f"<div class='bar-value'>{year16['rows']}</div>"
        "</div>"
        "<div class='bar-row'>"
        "<div class='bar-label'>Train rows 2017</div>"
        f"<div class='bar-track'><div class='bar-fill tone-c' style='width:{y17w:.2f}%'></div></div>"
        f"<div class='bar-value'>{year17['rows']}</div>"
        "</div>"
    )


def build_html(metrics: Dict, metrics_path: Path) -> str:
    y16 = metrics["year_2016"]
    y17 = metrics["year_2017"]
    created = parse_stamp(str(metrics.get("created_utc", "unknown")))

    gain16 = y16["holdout_baseline_mae"] - y16["holdout_tuned_mae"]
    gain17 = y17["holdout_baseline_mae"] - y17["holdout_tuned_mae"]

    html_text = f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>Zillow Prize - Kaggle Style Report</title>
  <style>
    :root {{
      --bg: #f5f4ef;
      --panel: #fffdf8;
      --ink: #19202a;
      --muted: #596271;
      --accent: #c54f2f;
      --accent-2: #0f7b6c;
      --line: #ddd3c2;
      --tone-a: #cb5f2a;
      --tone-b: #eb8e4d;
      --tone-c: #2b7f9e;
      --tone-d: #45a9c9;
      --shadow: 0 8px 24px rgba(18, 24, 33, 0.08);
    }}
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0;
      font-family: "Avenir Next", "Nunito Sans", "Segoe UI", sans-serif;
      color: var(--ink);
      background:
        radial-gradient(circle at 10% 20%, rgba(197, 79, 47, 0.1), transparent 35%),
        radial-gradient(circle at 90% 0%, rgba(15, 123, 108, 0.12), transparent 30%),
        var(--bg);
      line-height: 1.45;
    }}
    .wrap {{
      max-width: 1180px;
      margin: 0 auto;
      padding: 28px 18px 60px;
    }}
    .hero {{
      background: linear-gradient(130deg, #f7ede2 0%, #f4f8fa 60%, #ebf6f3 100%);
      border: 1px solid var(--line);
      border-radius: 18px;
      padding: 24px;
      box-shadow: var(--shadow);
      animation: rise 420ms ease-out;
    }}
    @keyframes rise {{
      from {{ transform: translateY(8px); opacity: 0; }}
      to {{ transform: translateY(0); opacity: 1; }}
    }}
    h1 {{
      margin: 0 0 12px;
      font-size: clamp(1.6rem, 2.8vw, 2.3rem);
      letter-spacing: 0.3px;
    }}
    h2 {{
      margin: 0 0 10px;
      font-size: 1.15rem;
      letter-spacing: 0.2px;
    }}
    h3 {{
      margin: 0 0 12px;
      font-size: 1.02rem;
    }}
    p {{
      margin: 8px 0;
      color: var(--muted);
    }}
    .grid {{
      margin-top: 18px;
      display: grid;
      gap: 14px;
      grid-template-columns: repeat(12, 1fr);
    }}
    .card {{
      background: var(--panel);
      border: 1px solid var(--line);
      border-radius: 14px;
      padding: 16px;
      box-shadow: var(--shadow);
    }}
    .col-12 {{ grid-column: span 12; }}
    .col-8 {{ grid-column: span 8; }}
    .col-6 {{ grid-column: span 6; }}
    .col-4 {{ grid-column: span 4; }}
    .col-3 {{ grid-column: span 3; }}
    .meta {{
      display: grid;
      grid-template-columns: repeat(4, minmax(0, 1fr));
      gap: 10px;
      margin-top: 16px;
    }}
    .meta .item {{
      background: #f9f7f2;
      border: 1px solid #e7dece;
      border-radius: 10px;
      padding: 10px 12px;
      min-height: 76px;
    }}
    .meta .item strong {{
      display: block;
      font-size: 1.1rem;
      color: var(--ink);
      margin-top: 4px;
    }}
    .bar-row {{
      display: grid;
      grid-template-columns: 155px 1fr 100px;
      gap: 10px;
      align-items: center;
      margin: 8px 0;
      font-size: 0.92rem;
    }}
    .bar-label {{
      color: var(--ink);
      font-weight: 600;
      word-break: break-word;
    }}
    .bar-track {{
      height: 14px;
      background: #ece7da;
      border-radius: 999px;
      overflow: hidden;
      border: 1px solid #dfd6c7;
    }}
    .bar-fill {{
      height: 100%;
      border-radius: 999px;
    }}
    .tone-a {{ background: var(--tone-a); }}
    .tone-b {{ background: var(--tone-b); }}
    .tone-c {{ background: var(--tone-c); }}
    .tone-d {{ background: var(--tone-d); }}
    .bar-value {{
      text-align: right;
      color: #233041;
      font-variant-numeric: tabular-nums;
    }}
    .flow {{
      display: grid;
      grid-template-columns: repeat(9, minmax(0, 1fr));
      gap: 8px;
      align-items: center;
      margin-top: 8px;
    }}
    .step {{
      border: 1px solid #e7dece;
      background: #fff8ef;
      border-radius: 10px;
      padding: 10px;
      font-size: 0.88rem;
      min-height: 76px;
    }}
    .arrow {{
      text-align: center;
      color: var(--accent);
      font-weight: 700;
      font-size: 1.2rem;
    }}
    .metric-grid {{
      display: grid;
      grid-template-columns: 1fr 1fr;
      gap: 10px;
    }}
    .metric-card {{
      border: 1px solid #e7dece;
      border-radius: 10px;
      padding: 10px 12px;
      background: #fffaf4;
    }}
    .metric-card h4 {{
      margin: 0 0 8px;
      font-size: 0.98rem;
    }}
    .metric-card p {{
      margin: 4px 0;
      font-size: 0.9rem;
    }}
    .accent-a {{ color: #9f3f20; }}
    .accent-b {{ color: #0d6559; }}
    code {{
      background: #f2ebe0;
      border: 1px solid #e3d8c8;
      border-radius: 6px;
      padding: 1px 5px;
      font-size: 0.9em;
    }}
    pre {{
      margin: 8px 0 0;
      background: #1f2630;
      color: #f7f3e8;
      border-radius: 10px;
      padding: 12px;
      overflow: auto;
      font-size: 0.84rem;
      line-height: 1.35;
    }}
    table {{
      width: 100%;
      border-collapse: collapse;
      margin-top: 8px;
    }}
    th, td {{
      text-align: left;
      padding: 8px;
      border-bottom: 1px solid #e6ddce;
      font-size: 0.9rem;
    }}
    .footer {{
      margin-top: 18px;
      color: #6a7382;
      font-size: 0.85rem;
      text-align: right;
    }}
    @media (max-width: 980px) {{
      .col-8, .col-6, .col-4, .col-3 {{ grid-column: span 12; }}
      .meta {{ grid-template-columns: repeat(2, minmax(0, 1fr)); }}
      .metric-grid {{ grid-template-columns: 1fr; }}
      .flow {{ grid-template-columns: 1fr; }}
      .arrow {{ transform: rotate(90deg); }}
      .bar-row {{ grid-template-columns: 120px 1fr 88px; gap: 8px; }}
    }}
  </style>
</head>
<body>
  <div class="wrap">
    <section class="hero">
      <h1>Zillow Prize: Extended Kaggle-Style Documentation</h1>
      <p>This HTML report extends the short markdown documentation with visual metrics, model flow, and feature analysis.</p>
      <p><strong>Source metrics:</strong> <code>{html.escape(str(metrics_path))}</code> | <strong>Created:</strong> {html.escape(created)}</p>
      <div class="meta">
        <div class="item"><span>Method</span><strong>{html.escape(metrics.get("method", "unknown"))}</strong></div>
        <div class="item"><span>2016 MAE Gain</span><strong>{gain16:.6f}</strong></div>
        <div class="item"><span>2017 MAE Gain</span><strong>{gain17:.6f}</strong></div>
        <div class="item"><span>Holdout Ratio</span><strong>{y16.get("holdout_ratio", 0.2):.2f}</strong></div>
      </div>
    </section>

    <section class="grid">
      <article class="card col-8">
        <h2>Project Objective</h2>
        <p>Predict <code>logerror</code> for six submission columns: <code>201610</code>, <code>201611</code>, <code>201612</code>, <code>201710</code>, <code>201711</code>, <code>201712</code>.</p>
        <h3>Model Strategy</h3>
        <p>Year-specific target encoding across property groups, automatic feature weighting on holdout MAE, shrinkage for sparse groups, and blended parcel-history fallback.</p>
      </article>
      <article class="card col-4">
        <h2>Data Volume</h2>
        {dataset_rows(y16, y17)}
        <p><strong>Parcel count 2016:</strong> {y16["parcel_count"]}</p>
        <p><strong>Parcel count 2017:</strong> {y17["parcel_count"]}</p>
      </article>

      <article class="card col-12">
        <h2>Pipeline Flow</h2>
        <div class="flow">
          <div class="step"><strong>1) Load</strong><br/>Read train + properties per year.</div>
          <div class="arrow">&#8594;</div>
          <div class="step"><strong>2) Build Features</strong><br/>Bins, geo buckets, and interaction keys.</div>
          <div class="arrow">&#8594;</div>
          <div class="step"><strong>3) Holdout Tuning</strong><br/>Search feature-specific shrinkage k and weights.</div>
          <div class="arrow">&#8594;</div>
          <div class="step"><strong>4) Refit Full Data</strong><br/>Train final year models with tuned config.</div>
          <div class="arrow">&#8594;</div>
          <div class="step"><strong>5) Submission</strong><br/>Predict all ParcelIds and write Kaggle CSV.</div>
        </div>
      </article>

      <article class="card col-6">
        <h2>Holdout MAE Comparison</h2>
        {mae_compare_rows(y16, y17)}
      </article>
      <article class="card col-6">
        <h2>Year-by-Year Gains</h2>
        <div class="metric-grid">
          {mae_block("Year 2016", y16["holdout_baseline_mae"], y16["holdout_tuned_mae"], "accent-a")}
          {mae_block("Year 2017", y17["holdout_baseline_mae"], y17["holdout_tuned_mae"], "accent-b")}
        </div>
      </article>

      <article class="card col-6">
        <h2>Feature Weights (2016)</h2>
        {make_weight_rows(y16.get("feature_weights", {}), "tone-a")}
      </article>
      <article class="card col-6">
        <h2>Feature Weights (2017)</h2>
        {make_weight_rows(y17.get("feature_weights", {}), "tone-c")}
      </article>

      <article class="card col-6">
        <h2>Feature Improvements (2016, Top 10)</h2>
        {make_improvement_rows(y16.get("feature_improvement", {}), "tone-b")}
      </article>
      <article class="card col-6">
        <h2>Feature Improvements (2017, Top 10)</h2>
        {make_improvement_rows(y17.get("feature_improvement", {}), "tone-d")}
      </article>

      <article class="card col-6">
        <h2>Reproducibility</h2>
        <p>Run the competitive pipeline and then refresh this HTML report:</p>
<pre>python3 zillow_competitive_submission.py --data-dir input --output-dir outputs --holdout-ratio 0.2
python3 generate_kaggle_html_report.py</pre>
      </article>

      <article class="card col-6">
        <h2>Output Artifacts</h2>
        <table>
          <thead>
            <tr><th>File</th><th>Purpose</th></tr>
          </thead>
          <tbody>
            <tr><td><code>outputs/submission_competitive_*.csv</code></td><td>Full Kaggle submission predictions</td></tr>
            <tr><td><code>outputs/metrics_competitive_*.json</code></td><td>Holdout diagnostics and feature stats</td></tr>
            <tr><td><code>downloads/zillow_submission_competitive.csv</code></td><td>Convenience copy of latest submission</td></tr>
            <tr><td><code>docs/zillow_kaggle_report.html</code></td><td>This expanded visual documentation</td></tr>
          </tbody>
        </table>
      </article>
    </section>
    <p class="footer">Generated by generate_kaggle_html_report.py</p>
  </div>
</body>
</html>
"""
    return html_text


def main() -> None:
    args = parse_args()
    metrics_path = args.metrics or latest_metrics_file()
    metrics = read_metrics(metrics_path)

    out_path = args.output
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(build_html(metrics, metrics_path), encoding="utf-8")
    print(f"report written to: {out_path}")


if __name__ == "__main__":
    main()
