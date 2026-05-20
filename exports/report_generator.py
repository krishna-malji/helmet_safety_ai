"""
exports/report_generator.py
────────────────────────────
Generates shift-end safety compliance reports.

Output formats
──────────────
• CSV   — raw violation log (machine-readable, importable to Excel)
• HTML  — formatted shift report with summary tables and charts
• JSON  — structured data for external integrations

Usage
─────
    from exports.report_generator import ReportGenerator
    rg = ReportGenerator()
    rg.generate_all(alerts=alert_history, metrics=metrics_tracker)
"""

from __future__ import annotations

import csv
import json
import logging
import time
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from safety.compliance_checker import Alert
    from utils.metrics import MetricsTracker

logger = logging.getLogger(__name__)

_HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>SafeGuard AI — Shift Report</title>
<style>
  @import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;600&display=swap');
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  body {{ font-family: 'IBM Plex Mono', monospace; background: #070d14; color: #c8d8e8; padding: 32px; }}
  h1   {{ color: #00ff9d; font-size: 1.6rem; margin-bottom: 4px; }}
  h2   {{ color: #00b8ff; font-size: 1rem; margin: 24px 0 10px; border-bottom: 1px solid #1a3a5c; padding-bottom: 6px; }}
  .subtitle {{ color: #4a7a9b; font-size: 0.75rem; margin-bottom: 32px; }}
  .kpi-row {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(140px, 1fr)); gap: 12px; margin: 20px 0; }}
  .kpi {{ background: #0a1828; border: 1px solid #1a3a5c; border-radius: 6px; padding: 14px 18px; text-align: center; }}
  .kpi .value {{ font-size: 1.8rem; font-weight: 600; line-height: 1.1; }}
  .kpi .label {{ font-size: 0.65rem; color: #4a7a9b; letter-spacing: 0.15em; margin-top: 4px; }}
  .green {{ color: #00ff9d; }} .red {{ color: #ff4444; }} .yellow {{ color: #ffd700; }} .blue {{ color: #00b8ff; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 0.78rem; margin-top: 8px; }}
  th    {{ background: #0a1828; color: #4a7a9b; text-align: left; padding: 8px 12px; letter-spacing: 0.1em; font-size: 0.65rem; border-bottom: 1px solid #1a3a5c; }}
  td    {{ padding: 8px 12px; border-bottom: 1px solid #0d1e30; }}
  tr:hover td {{ background: #0d1e30; }}
  .badge {{ display: inline-block; padding: 2px 8px; border-radius: 3px; font-size: 0.65rem; font-weight: 600; }}
  .badge-critical {{ background: #ff444422; color: #ff4444; border: 1px solid #ff444444; }}
  .badge-warning  {{ background: #ffd70022; color: #ffd700; border: 1px solid #ffd70044; }}
  footer {{ margin-top: 40px; color: #1a3a5c; font-size: 0.65rem; text-align: center; }}
</style>
</head>
<body>
<h1>⛑️ SafeGuard AI — Shift Safety Report</h1>
<p class="subtitle">Generated: {generated_at} &nbsp;|&nbsp; Session duration: {uptime}</p>

<h2>Key Performance Indicators</h2>
<div class="kpi-row">
  <div class="kpi"><div class="value blue">{total_frames}</div><div class="label">FRAMES PROCESSED</div></div>
  <div class="kpi"><div class="value blue">{avg_fps}</div><div class="label">AVG FPS</div></div>
  <div class="kpi"><div class="value blue">{avg_inference_ms}ms</div><div class="label">AVG INFERENCE</div></div>
  <div class="kpi"><div class="value {compliance_color}">{compliance_rate}</div><div class="label">COMPLIANCE RATE</div></div>
  <div class="kpi"><div class="value red">{total_violations}</div><div class="label">TOTAL VIOLATIONS</div></div>
  <div class="kpi"><div class="value yellow">{total_alerts}</div><div class="label">ALERTS FIRED</div></div>
</div>

<h2>Violation Log ({total_alerts} alerts)</h2>
{violations_table}

<h2>Violations by PPE Type</h2>
{ppe_breakdown_table}

<h2>Violations by Zone</h2>
{zone_breakdown_table}

<footer>SafeGuard AI v2.4 &nbsp;·&nbsp; YOLOv12 + DeepSORT &nbsp;·&nbsp; Confidential — Internal Use Only</footer>
</body>
</html>"""


class ReportGenerator:
    """
    Generates CSV, HTML, and JSON shift reports from alert history and metrics.
    """

    def __init__(self, output_dir: str = "exports/reports") -> None:
        self._output_dir = Path(output_dir)
        self._output_dir.mkdir(parents=True, exist_ok=True)

    # ── Public ───────────────────────────────────────────────

    def generate_all(
        self,
        alerts: list["Alert"],
        metrics: "MetricsTracker",
        tag: str = "",
    ) -> dict[str, str]:
        """
        Generate all report formats.

        Returns
        -------
        dict with keys "csv", "html", "json" → file paths
        """
        ts  = time.strftime("%Y%m%d_%H%M%S")
        pfx = f"shift_report_{ts}" + (f"_{tag}" if tag else "")

        paths = {
            "csv":  self.to_csv(alerts, str(self._output_dir / f"{pfx}.csv")),
            "html": self.to_html(alerts, metrics, str(self._output_dir / f"{pfx}.html")),
            "json": self.to_json(alerts, metrics, str(self._output_dir / f"{pfx}.json")),
        }
        logger.info("Reports written: %s", paths)
        return paths

    def to_csv(self, alerts: list["Alert"], path: str) -> str:
        """Write alerts to a flat CSV file."""
        fields = ["time", "worker_id", "worker_name", "zone", "missing_ppe", "severity", "camera_id"]
        with open(path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            for a in alerts:
                w.writerow({
                    "time":        a.time_str,
                    "worker_id":   a.track_id,
                    "worker_name": a.worker_name,
                    "zone":        a.zone,
                    "missing_ppe": ", ".join(a.missing_ppe),
                    "severity":    a.severity,
                    "camera_id":   a.camera_id or "",
                })
        logger.info("CSV report → %s", path)
        return path

    def to_html(
        self,
        alerts: list["Alert"],
        metrics: "MetricsTracker",
        path: str,
    ) -> str:
        """Render a full HTML shift report."""
        summary = metrics.summary()

        # Violation rows
        if alerts:
            rows = "\n".join(
                f"""<tr>
                  <td>{a.time_str}</td>
                  <td>{a.worker_name}</td>
                  <td>{a.zone}</td>
                  <td>{", ".join(a.missing_ppe).replace("_"," ").title()}</td>
                  <td><span class="badge badge-{a.severity}">{a.severity.upper()}</span></td>
                  <td>CAM-{a.camera_id:02d}</td>
                </tr>"""
                for a in alerts
            )
            viol_table = (
                "<table><thead><tr>"
                "<th>TIME</th><th>WORKER</th><th>ZONE</th><th>MISSING PPE</th><th>SEVERITY</th><th>CAMERA</th>"
                "</tr></thead><tbody>" + rows + "</tbody></table>"
            )
        else:
            viol_table = "<p style='color:#00ff9d;margin-top:8px'>✅ No violations recorded this shift.</p>"

        # PPE breakdown
        ppe_counts: dict[str, int] = {}
        for a in alerts:
            for item in a.missing_ppe:
                ppe_counts[item] = ppe_counts.get(item, 0) + 1
        if ppe_counts:
            ppe_rows = "\n".join(
                f"<tr><td>{k.replace('_',' ').title()}</td><td class='red'>{v}</td></tr>"
                for k, v in sorted(ppe_counts.items(), key=lambda x: -x[1])
            )
            ppe_table = "<table><thead><tr><th>PPE ITEM</th><th>VIOLATIONS</th></tr></thead><tbody>" + ppe_rows + "</tbody></table>"
        else:
            ppe_table = "<p style='color:#00ff9d'>No PPE violations recorded.</p>"

        # Zone breakdown
        zone_counts: dict[str, int] = {}
        for a in alerts:
            zone_counts[a.zone] = zone_counts.get(a.zone, 0) + 1
        if zone_counts:
            zone_rows = "\n".join(
                f"<tr><td>{z}</td><td class='red'>{c}</td></tr>"
                for z, c in sorted(zone_counts.items(), key=lambda x: -x[1])
            )
            zone_table = "<table><thead><tr><th>ZONE</th><th>VIOLATIONS</th></tr></thead><tbody>" + zone_rows + "</tbody></table>"
        else:
            zone_table = "<p style='color:#00ff9d'>No zone violations recorded.</p>"

        rate_str = summary.get("avg_compliance_rate", "100%")
        rate_val = float(rate_str.strip("%")) / 100 if "%" in rate_str else 1.0
        compliance_color = "green" if rate_val >= 0.9 else "yellow" if rate_val >= 0.7 else "red"

        html = _HTML_TEMPLATE.format(
            generated_at=time.strftime("%Y-%m-%d %H:%M:%S"),
            uptime=summary.get("uptime", "—"),
            total_frames=f'{summary.get("total_frames", 0):,}',
            avg_fps=summary.get("avg_fps", 0),
            avg_inference_ms=summary.get("avg_inference_ms", 0),
            compliance_rate=rate_str,
            compliance_color=compliance_color,
            total_violations=summary.get("total_violations", 0),
            total_alerts=len(alerts),
            violations_table=viol_table,
            ppe_breakdown_table=ppe_table,
            zone_breakdown_table=zone_table,
        )

        with open(path, "w", encoding="utf-8") as f:
            f.write(html)
        logger.info("HTML report → %s", path)
        return path

    def to_json(
        self,
        alerts: list["Alert"],
        metrics: "MetricsTracker",
        path: str,
    ) -> str:
        """Write a structured JSON report."""
        data = {
            "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "summary":      metrics.summary(),
            "violations_per_hour": metrics.violations_per_hour(),
            "alerts": [
                {
                    "time":       a.time_str,
                    "track_id":   a.track_id,
                    "name":       a.worker_name,
                    "zone":       a.zone,
                    "missing":    a.missing_ppe,
                    "severity":   a.severity,
                    "camera_id":  a.camera_id,
                }
                for a in alerts
            ],
            "ppe_violation_counts": _count_by(alerts, lambda a: a.missing_ppe),
            "zone_violation_counts": _count_by_key(alerts, lambda a: a.zone),
        }
        with open(path, "w") as f:
            json.dump(data, f, indent=2)
        logger.info("JSON report → %s", path)
        return path


# ── Helpers ───────────────────────────────────────────────────

def _count_by(alerts, key_fn) -> dict:
    counts: dict = {}
    for a in alerts:
        for item in key_fn(a):
            counts[item] = counts.get(item, 0) + 1
    return counts


def _count_by_key(alerts, key_fn) -> dict:
    counts: dict = {}
    for a in alerts:
        k = key_fn(a)
        counts[k] = counts.get(k, 0) + 1
    return counts
