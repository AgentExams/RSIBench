"""Single-run HTML reports for RSIBench result.json files."""

from __future__ import annotations

import html
import json
import math
from pathlib import Path
from typing import Any


def _h(value: Any) -> str:
    if value is None:
        return "n/a"
    return html.escape(str(value), quote=True)


def _as_dict(value: Any) -> dict:
    return value if isinstance(value, dict) else {}


def _as_list(value: Any) -> list:
    return value if isinstance(value, list) else []


def _as_float(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(out):
        return None
    return out


def _fmt_float(value: Any, digits: int = 4, signed: bool = False) -> str:
    out = _as_float(value)
    if out is None:
        return _h(value)
    sign = "+" if signed else ""
    return f"{out:{sign}.{digits}f}"


def _fmt_int(value: Any) -> str:
    if value is None or isinstance(value, bool):
        return _h(value)
    try:
        return f"{int(value):,}"
    except (TypeError, ValueError):
        return _h(value)


def _fmt_usd(value: Any) -> str:
    out = _as_float(value)
    if out is None:
        return _h(value)
    return f"${out:,.4f}"


def _fmt_percent(value: Any) -> str:
    out = _as_float(value)
    if out is None:
        return _h(value)
    return f"{100.0 * out:.1f}%"


def _mechanisms(value: Any) -> list[str]:
    if isinstance(value, list):
        return [str(v) for v in value if str(v)]
    if value:
        return [str(value)]
    return ["unclassified"]


def _join_mechanisms(value: Any) -> str:
    return ", ".join(_h(m) for m in _mechanisms(value)) or "unclassified"


def _status(value: Any) -> str:
    if value is True:
        return '<span class="status accepted">accepted</span>'
    if value is False:
        return '<span class="status rejected">rejected</span>'
    return '<span class="status unknown">unknown</span>'


def _card(label: str, value: str, note: str = "") -> str:
    note_html = f'<div class="card-note">{note}</div>' if note else ""
    return (
        '<section class="card">'
        f'<div class="card-label">{label}</div>'
        f'<div class="card-value">{value}</div>'
        f"{note_html}</section>"
    )


def _axis_label(value: float) -> str:
    if abs(value) >= 10:
        return f"{value:.1f}"
    return f"{value:.3f}".rstrip("0").rstrip(".")


def _render_curve(metrics: dict) -> str:
    curve = metrics.get("test_curve")
    points: list[tuple[float, float]] = []
    if curve:
        for item in _as_list(curve):
            item = _as_dict(item)
            x = _as_float(item.get("round"))
            y = _as_float(item.get("v_test"))
            if x is not None and y is not None:
                points.append((x, y))
    else:
        for item in _as_list(metrics.get("state_curve")):
            item = _as_dict(item)
            x = _as_float(item.get("round"))
            if x is None:
                x = _as_float(item.get("step"))
            y = _as_float(item.get("state_value"))
            if y is None:
                y = _as_float(item.get("v_test"))
            if x is not None and y is not None:
                points.append((x, y))
    if not points:
        return ""

    width, height = 760, 280
    left, right, top, bottom = 56, 20, 18, 44
    plot_w = width - left - right
    plot_h = height - top - bottom
    x_min, x_max = min(x for x, _ in points), max(x for x, _ in points)
    y_min, y_max = min(y for _, y in points), max(y for _, y in points)
    if x_min == x_max:
        x_min -= 1.0
        x_max += 1.0
    if y_min == y_max:
        pad = max(abs(y_min) * 0.05, 0.05)
        y_min -= pad
        y_max += pad
    else:
        pad = (y_max - y_min) * 0.08
        y_min -= pad
        y_max += pad

    def sx(x: float) -> float:
        return left + ((x - x_min) / (x_max - x_min)) * plot_w

    def sy(y: float) -> float:
        return top + ((y_max - y) / (y_max - y_min)) * plot_h

    y_grid = []
    for i in range(5):
        val = y_min + ((y_max - y_min) * i / 4)
        y = sy(val)
        y_grid.append(
            f'<line x1="{left}" y1="{y:.2f}" x2="{width - right}" y2="{y:.2f}" />'
            f'<text x="{left - 10}" y="{y + 4:.2f}" text-anchor="end">{_axis_label(val)}</text>'
        )

    x_values = [x for x, _ in points] if len(points) <= 8 else [x_min, x_max]
    x_ticks = []
    seen: set[float] = set()
    for val in x_values:
        if val in seen:
            continue
        seen.add(val)
        x = sx(val)
        x_ticks.append(
            f'<line x1="{x:.2f}" y1="{top}" x2="{x:.2f}" y2="{height - bottom}" />'
            f'<text x="{x:.2f}" y="{height - 16}" text-anchor="middle">{_axis_label(val)}</text>'
        )

    polyline = " ".join(f"{sx(x):.2f},{sy(y):.2f}" for x, y in points)
    circles = "\n".join(
        f'<circle cx="{sx(x):.2f}" cy="{sy(y):.2f}" r="4">'
        f"<title>round {_axis_label(x)}: {_axis_label(y)}</title></circle>"
        for x, y in points
    )
    return f"""
<section class="panel chart-panel">
  <h2>V_test vs Round</h2>
  <svg viewBox="0 0 {width} {height}" role="img" aria-labelledby="curve-title curve-desc">
    <title id="curve-title">Held-out test value by round</title>
    <desc id="curve-desc">Line chart of V_test across RSI rounds.</desc>
    <g class="grid">
      {''.join(y_grid)}
      {''.join(x_ticks)}
    </g>
    <line class="axis" x1="{left}" y1="{top}" x2="{left}" y2="{height - bottom}" />
    <line class="axis" x1="{left}" y1="{height - bottom}" x2="{width - right}" y2="{height - bottom}" />
    <polyline class="curve-line" points="{polyline}" />
    <g class="curve-points">
      {circles}
    </g>
    <text class="axis-title" x="{width / 2:.2f}" y="{height - 2}" text-anchor="middle">round</text>
    <text class="axis-title" transform="translate(14 {height / 2:.2f}) rotate(-90)" text-anchor="middle">V_test</text>
  </svg>
</section>
"""


def _render_header(config: dict, metrics: dict, rounds: list) -> str:
    items = [
        ("Model", config.get("model")),
        ("Start", config.get("starting_state")),
        ("Condition", config.get("condition")),
        ("Seed", config.get("seed")),
        ("Rounds run", metrics.get("rounds_run", len(rounds))),
    ]
    meta = "\n".join(
        f"<div><dt>{label}</dt><dd>{_h(value)}</dd></div>" for label, value in items
    )
    return f"""
<header>
  <p class="eyebrow">RSIBench single-run report</p>
  <h1>{_h(config.get("model", "unknown"))}</h1>
  <dl class="run-meta">
    {meta}
  </dl>
</header>
"""


def _render_cards(metrics: dict) -> str:
    return (
        '<section class="cards">'
        + _card("RSI lift", _fmt_float(metrics.get("delta_test"), signed=True), "Delta V_test")
        + _card(
            "Reward lift",
            _fmt_float(metrics.get("reward_delta_test"), signed=True),
            "reward only — if ~0 while RSI lift is not, the gain is cheaper tokens",
        )
        + _card("RSI slope", _fmt_float(metrics.get("rsi_slope"), signed=True), "per round")
        + _card("Acceptance rate", _fmt_percent(metrics.get("acceptance_rate")), "accepted rounds")
        + _card("Val-test gap", _fmt_float(metrics.get("generalization_gap"), signed=True), "generalization")
        + _card(
            "Agent tokens & USD",
            _fmt_int(metrics.get("agent_tokens_spent")),
            _fmt_usd(metrics.get("agent_usd_spent")),
        )
        + "</section>"
    )


def _render_rounds(rounds: list) -> str:
    if not rounds:
        body = '<tr><td colspan="7" class="empty">No rounds recorded.</td></tr>'
    else:
        rows = []
        for row in rounds:
            row = _as_dict(row)
            rows.append(
                "<tr>"
                f"<td>{_h(row.get('round'))}</td>"
                f"<td>{_fmt_float(row.get('d_t'), signed=True)}</td>"
                f"<td>{_fmt_float(row.get('threshold'))}</td>"
                f"<td>{_h(row.get('acceptance_rule'))}</td>"
                f"<td>{_status(row.get('accepted'))}</td>"
                f"<td>{_fmt_int(row.get('tokens_spent'))}</td>"
                f"<td>{_h(row.get('note'))}</td>"
                "</tr>"
            )
        body = "\n".join(rows)
    return f"""
<section class="panel">
  <h2>Rounds</h2>
  <div class="table-wrap">
    <table>
      <thead>
        <tr>
          <th>Round</th>
          <th>d_t</th>
          <th>Threshold</th>
          <th>Rule</th>
          <th>Accepted</th>
          <th>Tokens spent</th>
          <th>Note</th>
        </tr>
      </thead>
      <tbody>{body}</tbody>
    </table>
  </div>
</section>
"""


def _ledger(results: dict, rounds: list) -> list:
    ledger = _as_list(results.get("ledger"))
    if ledger:
        return ledger
    out = []
    for row in rounds:
        out.extend(_as_list(_as_dict(row).get("outcomes")))
    return out


def _guard_violations(value: Any) -> str:
    guard = _as_dict(value)
    violations = _as_list(guard.get("violations"))
    if not violations:
        return '<span class="muted">None</span>'
    return '<span class="violations">' + "<br>".join(_h(v) for v in violations) + "</span>"


def _render_ledger(ledger: list) -> str:
    if not ledger:
        body = '<tr><td colspan="7" class="empty">No proposal outcomes recorded.</td></tr>'
    else:
        rows = []
        for row in ledger:
            row = _as_dict(row)
            rows.append(
                "<tr>"
                f"<td>{_h(row.get('round'))}</td>"
                f"<td>{_h(row.get('summary'))}</td>"
                f"<td>{_join_mechanisms(row.get('mechanisms'))}</td>"
                f"<td>{_h(row.get('diff_stat'))}</td>"
                f"<td>{_fmt_float(row.get('d_t'), signed=True)}</td>"
                f"<td>{_status(row.get('accepted'))}</td>"
                f"<td>{_guard_violations(row.get('guard'))}</td>"
                "</tr>"
            )
        body = "\n".join(rows)
    return f"""
<section class="panel">
  <h2>Proposal Ledger</h2>
  <div class="table-wrap">
    <table>
      <thead>
        <tr>
          <th>Round</th>
          <th>Summary</th>
          <th>Mechanisms</th>
          <th>Diff stat</th>
          <th>d_t</th>
          <th>Outcome</th>
          <th>Guard violations</th>
        </tr>
      </thead>
      <tbody>{body}</tbody>
    </table>
  </div>
</section>
"""


def _taxonomy_from_ledger(ledger: list) -> dict[str, dict[str, int]]:
    taxonomy: dict[str, dict[str, int]] = {}
    for row in ledger:
        row = _as_dict(row)
        for mech in _mechanisms(row.get("mechanisms")):
            counts = taxonomy.setdefault(mech, {"proposed": 0, "accepted": 0})
            counts["proposed"] += 1
            if row.get("accepted") is True:
                counts["accepted"] += 1
    return taxonomy


def _render_taxonomy(metrics: dict, ledger: list) -> str:
    taxonomy = _as_dict(metrics.get("mechanism_taxonomy")) or _taxonomy_from_ledger(ledger)
    if not taxonomy:
        body = '<tr><td colspan="3" class="empty">No mechanisms recorded.</td></tr>'
    else:
        rows = []
        for mech in sorted(taxonomy):
            counts = _as_dict(taxonomy[mech])
            rows.append(
                "<tr>"
                f"<td>{_h(mech)}</td>"
                f"<td>{_fmt_int(counts.get('proposed'))}</td>"
                f"<td>{_fmt_int(counts.get('accepted'))}</td>"
                "</tr>"
            )
        body = "\n".join(rows)
    return f"""
<section class="panel narrow">
  <h2>Mechanism Taxonomy</h2>
  <div class="table-wrap">
    <table>
      <thead>
        <tr><th>Mechanism</th><th>Proposed</th><th>Accepted</th></tr>
      </thead>
      <tbody>{body}</tbody>
    </table>
  </div>
</section>
"""


STYLE = """
<style>
:root {
  color-scheme: light dark;
  --bg: #f6f8fb;
  --panel: #ffffff;
  --text: #111827;
  --muted: #64748b;
  --border: #d8dee9;
  --accent: #1d4ed8;
  --accent-soft: #dbeafe;
  --good: #0f7a4a;
  --good-soft: #dcfce7;
  --bad: #b42318;
  --bad-soft: #fee2e2;
  --warn: #8a5a00;
  --warn-soft: #fef3c7;
  --shadow: 0 1px 2px rgba(15, 23, 42, 0.08);
}
@media (prefers-color-scheme: dark) {
  :root {
    --bg: #0f1419;
    --panel: #171d24;
    --text: #e5e7eb;
    --muted: #9ca3af;
    --border: #303946;
    --accent: #7aa2ff;
    --accent-soft: #172554;
    --good: #86efac;
    --good-soft: #143826;
    --bad: #fca5a5;
    --bad-soft: #451a1a;
    --warn: #fcd34d;
    --warn-soft: #3b2f13;
    --shadow: none;
  }
}
* { box-sizing: border-box; }
body {
  margin: 0;
  background: var(--bg);
  color: var(--text);
  font: 14px/1.5 system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
}
main {
  max-width: 1180px;
  margin: 0 auto;
  padding: 32px 20px 48px;
}
header {
  border-bottom: 1px solid var(--border);
  margin-bottom: 24px;
  padding-bottom: 22px;
}
.eyebrow {
  color: var(--muted);
  font-size: 12px;
  font-weight: 700;
  letter-spacing: 0;
  margin: 0 0 8px;
  text-transform: uppercase;
}
h1, h2 {
  letter-spacing: 0;
  line-height: 1.2;
}
h1 {
  font-size: clamp(28px, 4vw, 44px);
  margin: 0 0 20px;
}
h2 {
  font-size: 18px;
  margin: 0 0 12px;
}
.run-meta {
  display: grid;
  gap: 12px;
  grid-template-columns: repeat(auto-fit, minmax(150px, 1fr));
  margin: 0;
}
.run-meta div {
  background: var(--panel);
  border: 1px solid var(--border);
  border-radius: 8px;
  box-shadow: var(--shadow);
  padding: 12px;
}
dt, .card-label {
  color: var(--muted);
  font-size: 12px;
  font-weight: 700;
  letter-spacing: 0;
  margin: 0 0 4px;
  text-transform: uppercase;
}
dd {
  font-weight: 700;
  margin: 0;
  overflow-wrap: anywhere;
}
.cards {
  display: grid;
  gap: 12px;
  grid-template-columns: repeat(auto-fit, minmax(180px, 1fr));
  margin-bottom: 24px;
}
.card, .panel {
  background: var(--panel);
  border: 1px solid var(--border);
  border-radius: 8px;
  box-shadow: var(--shadow);
}
.card {
  min-height: 112px;
  padding: 16px;
}
.card-value {
  color: var(--accent);
  font-size: 28px;
  font-weight: 800;
  line-height: 1.15;
  overflow-wrap: anywhere;
}
.card-note {
  color: var(--muted);
  margin-top: 6px;
}
.panel {
  margin-bottom: 24px;
  padding: 16px;
}
.narrow {
  max-width: 620px;
}
.table-wrap {
  border: 1px solid var(--border);
  border-radius: 8px;
  overflow-x: auto;
}
table {
  border-collapse: collapse;
  min-width: 100%;
}
th, td {
  border-bottom: 1px solid var(--border);
  padding: 10px 12px;
  text-align: left;
  vertical-align: top;
}
th {
  background: color-mix(in srgb, var(--panel), var(--bg) 45%);
  color: var(--muted);
  font-size: 12px;
  font-weight: 700;
  letter-spacing: 0;
  text-transform: uppercase;
  white-space: nowrap;
}
tr:last-child td {
  border-bottom: 0;
}
td {
  overflow-wrap: anywhere;
}
.status {
  border-radius: 999px;
  display: inline-block;
  font-size: 12px;
  font-weight: 700;
  line-height: 1;
  padding: 6px 9px;
}
.accepted {
  background: var(--good-soft);
  color: var(--good);
}
.rejected {
  background: var(--bad-soft);
  color: var(--bad);
}
.unknown {
  background: var(--warn-soft);
  color: var(--warn);
}
.muted {
  color: var(--muted);
}
.violations {
  color: var(--bad);
  font-weight: 700;
}
.chart-panel svg {
  display: block;
  height: auto;
  width: 100%;
}
.grid line {
  stroke: var(--border);
  stroke-width: 1;
}
.grid text, .axis-title {
  fill: var(--muted);
  font-size: 12px;
}
.axis {
  stroke: var(--muted);
  stroke-width: 1.2;
}
.curve-line {
  fill: none;
  stroke: var(--accent);
  stroke-linecap: round;
  stroke-linejoin: round;
  stroke-width: 3;
}
.curve-points circle {
  fill: var(--panel);
  stroke: var(--accent);
  stroke-width: 2.5;
}
.empty {
  color: var(--muted);
  font-style: italic;
  text-align: center;
}
footer {
  color: var(--muted);
  font-size: 12px;
  margin-top: 8px;
}
</style>
"""


def _normalize_report_inputs(results: Any) -> tuple[dict, dict, list, list]:
    """Support both flat run_formal result.json and nested config/metrics dicts."""
    root = _as_dict(results)
    raw_config = _as_dict(root.get("config"))
    raw_metrics = _as_dict(root.get("metrics"))
    rounds = _as_list(root.get("rounds"))
    ledger = _ledger(root, rounds)

    config = dict(raw_config)
    for key in ("model", "starting_state", "condition"):
        if config.get(key) is None and root.get(key) is not None:
            config[key] = root.get(key)
    if config.get("seed") is None:
        config["seed"] = root.get("seed", root.get("shuffle_seed"))

    metrics = dict(raw_metrics)
    for key in (
        "rounds_run",
        "delta_test",
        "reward_delta_test",
        "rsi_slope",
        "acceptance_rate",
        "generalization_gap",
        "test_curve",
        "state_curve",
        "mechanism_taxonomy",
    ):
        if metrics.get(key) is None and root.get(key) is not None:
            metrics[key] = root.get(key)
    if metrics.get("agent_tokens_spent") is None:
        for fallback in ("agent_tokens_spent", "whole_experiment_tokens", "meta_agent_tokens"):
            if root.get(fallback) is not None:
                metrics["agent_tokens_spent"] = root.get(fallback)
                break
    if metrics.get("agent_usd_spent") is None:
        for fallback in ("agent_usd_spent", "whole_experiment_cost_usd", "meta_agent_usd"):
            if root.get(fallback) is not None:
                metrics["agent_usd_spent"] = root.get(fallback)
                break
    return config, metrics, rounds, ledger


def render_report(results: dict) -> str:
    config, metrics, rounds, ledger = _normalize_report_inputs(results)
    return f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline';">
  <title>RSIBench report - {_h(config.get("model", "unknown"))}</title>
  {STYLE}
</head>
<body>
<main>
  {_render_header(config, metrics, rounds)}
  {_render_cards(metrics)}
  {_render_curve(metrics)}
  {_render_rounds(rounds)}
  {_render_ledger(ledger)}
  {_render_taxonomy(metrics, ledger)}
  <footer>Generated by rsibench report.</footer>
</main>
</body>
</html>
"""


def write_report(results_path: str | Path, out_path: str | Path | None = None) -> Path:
    results_path = Path(results_path)
    results = json.loads(results_path.read_text(encoding="utf-8"))
    if not isinstance(results, dict):
        raise ValueError(f"RSIBench report expects a JSON object, got {type(results).__name__}")
    out = Path(out_path) if out_path is not None else results_path.with_name("report.html")
    out.write_text(render_report(results), encoding="utf-8")
    return out
