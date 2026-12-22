"""Deterministic static HTML/CSS/JS Evidence Observatory generator (dense technical workbench)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .ledger import DEFAULT_REPO_SLUG, build_evidence_ledger

_INDEX_HTML = """<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <meta name="color-scheme" content="light dark">
  <title>Smartwatch Cardiac Triage · Evidence Observatory</title>
  <link rel="stylesheet" href="assets/styles.css">
</head>
<body>
  <div class="shell">
    <aside class="sidebar" aria-label="Evidence navigation">
      <div class="brand">
        <div class="brand-row">
          <span class="brand-name">Smartwatch Cardiac Triage</span>
          <span id="sb-gate-dot" class="dot" title="Safety gates"></span>
        </div>
        <div id="sb-sub" class="brand-sub">Evidence Ledger</div>
      </div>

      <div class="sb-selectors">
        <label>Inspect
          <select id="global-curr"></select>
        </label>
        <label>Compare vs
          <select id="global-base"></select>
        </label>
      </div>

      <nav class="nav" role="tablist" aria-label="Views">
        <button class="nav-btn active" data-view="overview" role="tab" aria-selected="true">Overview</button>
        <button class="nav-btn" data-view="virtual-trial" role="tab" aria-selected="false">Virtual Trial</button>
        <button class="nav-btn" data-view="scenarios" role="tab" aria-selected="false">Clinical Scenarios</button>
        <button class="nav-btn" data-view="trends" role="tab" aria-selected="false">Trends</button>
        <button class="nav-btn" data-view="adaptive" role="tab" aria-selected="false">Adaptive &amp; Bode</button>
        <button class="nav-btn" data-view="diff" role="tab" aria-selected="false">Model Diff</button>
        <button class="nav-btn" data-view="releases" role="tab" aria-selected="false">Model Versions</button>
      </nav>

      <div class="sb-footer">
        <a id="sb-repo-link" href="https://github.com/wsimmonds/smartwatch-cardiac-triage" target="_blank" rel="noopener">GitHub Repo &amp; Docs ↗</a>
        <a id="sb-release-link" href="https://github.com/wsimmonds/smartwatch-cardiac-triage/releases" target="_blank" rel="noopener">GitHub Releases ↗</a>
        <a href="data/evidence.json" download>evidence.json ↓</a>
        <div class="disclaimer">Statistical monitoring &amp; evolution dashboard only (not product documentation). Pre-clinical research; not cleared for clinical diagnosis.</div>
      </div>
    </aside>

    <main class="main">
      <!-- VIEW 1: OVERVIEW -->
      <section id="view-overview" class="view active" role="tabpanel">
        <header class="view-head">
          <div>
            <h1 id="ov-title">Release Overview</h1>
            <div id="ov-meta" class="meta"></div>
          </div>
          <div id="ov-gate-summary" class="gate-inline"></div>
        </header>

        <div class="intro-strip">
          <strong>Longitudinal Model-Evolution Observatory:</strong> Automated benchmark monitoring tracking <strong>AsyncWatchNet</strong> across internal model iterations (<code>v2.0 → latest</code>). This site is a statistical tracking &amp; evidence ledger — not product documentation. For project overview, architecture, limitations, and reproduction guides, see the <a href="https://github.com/wsimmonds/smartwatch-cardiac-triage" target="_blank" rel="noopener">AsyncWatchNet GitHub repository ↗</a>.
        </div>

        <div class="block">
          <div class="block-head">
            <h2>Sealed Test Vault (134,881 ECGs)</h2>
            <span id="ov-delta-note" class="meta"></span>
          </div>
          <div tabindex="0" role="region" aria-labelledby="ov-table-cap" class="table-wrap">
            <table>
              <caption id="ov-table-cap" class="sr-only">Sealed test vault summary</caption>
              <thead>
                <tr>
                  <th>Cohort</th>
                  <th class="num">3L AUROC</th>
                  <th class="num">Adaptive (3→4L)</th>
                  <th class="num">4L AUROC</th>
                  <th class="num">Scans</th>
                  <th class="num">Cov</th>
                  <th class="num">Clear T-</th>
                  <th class="num">Norm T-</th>
                  <th class="num">BER AUROC</th>
                </tr>
              </thead>
              <tbody id="ov-cohort-tbody"></tbody>
            </table>
          </div>
        </div>

        <div class="block">
          <div class="block-head">
            <h2>Evolution Across All Releases</h2>
            <div class="toolbar" style="margin-bottom:0">
              <label>Virtual Trial Noise
                <select id="ov-vt-noise">
                  <option value="apple_watch_s9_12db">Watch S9 (+12 dB)</option>
                  <option value="clean_hospital">Clean Hospital</option>
                  <option value="apple_watch_s9_6db">Watch S9 (+6 dB)</option>
                </select>
              </label>
              <label>Arm
                <select id="ov-vt-arm">
                  <option value="monotonic_3to4l">Adaptive 3→4L</option>
                  <option value="fixed_4l">Fixed 4L</option>
                  <option value="always_3l">Always 3L</option>
                </select>
              </label>
            </div>
          </div>
          <div class="grid-3">
            <div class="subchart">
              <div class="subchart-title">Sealed Vault Adaptive AUROC</div>
              <div id="ov-c-auroc" class="chart-area-xs"></div>
              <div id="ov-l-auroc" class="legend"></div>
            </div>
            <div class="subchart">
              <div class="subchart-title">Sens @ 95.9% Spec (Salinas 1-Card: 93.2%)</div>
              <div id="ov-c-s959" class="chart-area-xs"></div>
              <div id="ov-l-s959" class="legend"></div>
            </div>
            <div class="subchart">
              <div class="subchart-title">Sens @ 94.1% Spec (Salinas 2-Card: 86.6%)</div>
              <div id="ov-c-s941" class="chart-area-xs"></div>
              <div id="ov-l-s941" class="legend"></div>
            </div>
            <div class="subchart">
              <div class="subchart-title">3-Zone False Alerts % (lower is better)</div>
              <div id="ov-c-fa" class="chart-area-xs"></div>
              <div id="ov-l-fa" class="legend"></div>
            </div>
            <div class="subchart">
              <div class="subchart-title">Pure-Normal Safe Clearance T- (%)</div>
              <div id="ov-c-norm" class="chart-area-xs"></div>
              <div id="ov-l-norm" class="legend"></div>
            </div>
            <div class="subchart">
              <div class="subchart-title">4-Watch Causal Bode &amp; BER Stage-2</div>
              <div id="ov-c-bode" class="chart-area-xs"></div>
              <div id="ov-l-bode" class="legend"></div>
            </div>
          </div>
        </div>

        <div class="split-2">
          <div class="block">
            <div class="block-head">
              <h2>Top Wins <span id="ov-wins-pair" class="meta"></span></h2>
            </div>
            <ul id="ov-wins" class="compact-list"></ul>
          </div>
          <div class="block">
            <div class="block-head">
              <h2>Watch Items <span id="ov-watch-pair" class="meta"></span></h2>
            </div>
            <ul id="ov-watch" class="compact-list"></ul>
          </div>
        </div>

        <div class="block">
          <div class="block-head">
            <h2>Clinical Safety Gates</h2>
          </div>
          <div id="ov-gates" class="gates-row"></div>
        </div>
      </section>

      <!-- VIEW 2: VIRTUAL TRIAL -->
      <section id="view-virtual-trial" class="view" role="tabpanel">
        <header class="view-head">
          <div>
            <h1>Salinas-Matched Virtual Trial</h1>
            <div class="meta">Ref (Salinas et al., n=309): 1 Blinded Card 93.2% @ 95.9% spec · 2 Clin Cards 86.6% @ 94.1% spec</div>
          </div>
          <div class="toolbar">
            <label>Arm
              <select id="vt-arm">
                <option value="monotonic_3to4l">Adaptive 3→4L (Monotonic)</option>
                <option value="fixed_4l">Fixed 4L</option>
                <option value="always_3l">Always 3L</option>
              </select>
            </label>
          </div>
        </header>

        <div class="block">
          <div tabindex="0" role="region" aria-labelledby="vt-cap" class="table-wrap">
            <table>
              <caption id="vt-cap" class="sr-only">Virtual trial results</caption>
              <thead>
                <tr>
                  <th>Cohort</th>
                  <th>Noise Tier</th>
                  <th class="num">AUROC</th>
                  <th class="num">Sens@95.9%</th>
                  <th class="num">Sens@94.1%</th>
                  <th class="num">3Z Cov</th>
                  <th class="num">3Z T?</th>
                  <th class="num">3Z FA</th>
                  <th class="num">Ctrl T-</th>
                </tr>
              </thead>
              <tbody id="vt-tbody"></tbody>
            </table>
          </div>
        </div>
      </section>

      <!-- VIEW 2b: CLINICAL SCENARIOS -->
      <section id="view-scenarios" class="view" role="tabpanel">
        <header class="view-head">
          <div>
            <h1>Cited Clinical Deployment Scenarios (per 1,000 Patients)</h1>
            <div class="meta">Translates AsyncWatchNet's locked Adaptive (3→4L) held-out operating points into expected per-1,000 patient triage outcomes across three real-world symptomatic care settings with published ACS prevalence: US ED chest-pain intake, UK NHS 999 Category 2 dispatch, and LMIC/India prehospital clinics. All three scenarios use the equal-weighted mean of the two highest-confidence sealed-vault cohorts (<code>MIMIC-IV F9</code> + <code>PTB-XL F10</code>) for apples-to-apples comparison. Pre-clinical theoretical modeling only; a <code>T-</code> non-alert never rules out ACS or cancels emergency dispatch.</div>
          </div>
        </header>

        <div class="block">
          <div class="block-head">
            <h2>Per-1,000 Patient Outcomes</h2>
            <span id="sc-delta-note" class="meta"></span>
          </div>
          <div tabindex="0" role="region" aria-labelledby="sc-cap" class="table-wrap">
            <table>
              <caption id="sc-cap" class="sr-only">Clinical deployment scenario outcomes</caption>
              <thead>
                <tr>
                  <th>Scenario (Country)</th>
                  <th class="num">ACS Prev (Range)</th>
                  <th class="num">T+ Alerts (True / FA)</th>
                  <th class="num">PPV (T+)</th>
                  <th class="num">T? Refer</th>
                  <th class="num">T- Clear (Missed)</th>
                  <th class="num">NPV (T-)</th>
                </tr>
              </thead>
              <tbody id="sc-tbody"></tbody>
            </table>
          </div>
        </div>

        <div class="split-2">
          <div class="block">
            <div class="block-head"><h2>Evolution: PPV of T+ Alerts (%)</h2></div>
            <div id="sc-c-ppv" class="chart-area-xs"></div>
            <div id="sc-l-ppv" class="legend"></div>
          </div>
          <div class="block">
            <div class="block-head"><h2>Evolution: NPV of T- Non-Alert Tier (%)</h2></div>
            <div id="sc-c-npv" class="chart-area-xs"></div>
            <div id="sc-l-npv" class="legend"></div>
          </div>
          <div class="block">
            <div class="block-head"><h2>Evolution: Low-Prob T- per 1,000</h2></div>
            <div id="sc-c-clear" class="chart-area-xs"></div>
            <div id="sc-l-clear" class="legend"></div>
          </div>
          <div class="block">
            <div class="block-head"><h2>Evolution: Missed ACS per 1,000 (lower is better)</h2></div>
            <div id="sc-c-miss" class="chart-area-xs"></div>
            <div id="sc-l-miss" class="legend"></div>
          </div>
        </div>

        <div class="block">
          <div class="block-head"><h2>Primary Sources, Sensitivity Bounds &amp; Response-Time Hypothesis</h2></div>
          <div id="sc-citations" class="cite-list"></div>
        </div>
      </section>

      <!-- VIEW 3: TRENDS -->
      <section id="view-trends" class="view" role="tabpanel">
        <header class="view-head">
          <div>
            <h1>Longitudinal Trends</h1>
            <div class="meta">Track metric evolution across releases; toggle Δ or Error Rate (1 - AUROC) to inspect tight margins.</div>
          </div>
        </header>

        <div class="block">
          <div class="toolbar">
            <label>Source
              <select id="tr-source">
                <option value="clinical_eval">Sealed Vault Eval</option>
                <option value="virtual_trial">Virtual Trial</option>
                <option value="watch_bode">4-Watch Bode</option>
              </select>
            </label>
            <label>Cohort / Device
              <select id="tr-cohort"></select>
            </label>
            <label id="tr-noise-wrap">Noise Tier
              <select id="tr-noise">
                <option value="clean_hospital">Clean Hospital</option>
                <option value="apple_watch_s9_12db">Watch S9 (+12 dB)</option>
                <option value="apple_watch_s9_6db">Watch S9 (+6 dB)</option>
              </select>
            </label>
            <label id="tr-arm-wrap" style="display:none;">Lead Arm (All Cohorts)
              <select id="tr-arm">
                <option value="monotonic_3to4l">Adaptive (3→4L)</option>
                <option value="always_3l">Always 3L (v2.0→latest)</option>
                <option value="fixed_4l">Fixed 4L</option>
              </select>
            </label>
            <label>Metric
              <select id="tr-metric"></select>
            </label>
            <label>Y-Axis
              <select id="tr-ymode">
                <option value="absolute">Absolute</option>
                <option value="delta">Δ vs First Visible</option>
                <option value="error">Error (1 - AUROC)</option>
              </select>
            </label>
            <label>Window
              <select id="tr-window">
                <option value="all">All</option>
                <option value="last3">Last 3</option>
                <option value="last5">Last 5</option>
              </select>
            </label>
          </div>
          <div id="tr-chart" class="chart-area"></div>
          <div id="tr-legend" class="legend"></div>
        </div>

        <div class="block">
          <div class="block-head"><h2>Series Values</h2></div>
          <div tabindex="0" role="region" aria-labelledby="tr-tbl-cap" class="table-wrap">
            <table>
              <caption id="tr-tbl-cap" class="sr-only">Trend series values</caption>
              <thead id="tr-thead"></thead>
              <tbody id="tr-tbody"></tbody>
            </table>
          </div>
        </div>
      </section>

      <!-- VIEW 4: ADAPTIVE & BODE -->
      <section id="view-adaptive" class="view" role="tabpanel">
        <header class="view-head">
          <div>
            <h1>Adaptive 3→4L, Smartwatch Bode &amp; Slabs</h1>
            <div class="meta">Scan efficiency, commercial smartwatch filter retention, NSTDB motion ladder, and internal slab attribution.</div>
          </div>
        </header>

        <div class="split-2">
          <div class="block">
            <div class="block-head"><h2>Scan-Efficiency (3L → Adaptive → 4L)</h2></div>
            <div id="ad-pareto" class="chart-area-sm"></div>
          </div>
          <div class="block">
            <div class="block-head"><h2>Head-0 Slab Energy Across Releases</h2></div>
            <div id="ad-slabs" class="chart-area-sm"></div>
          </div>
        </div>

        <div class="split-2">
          <div class="block">
            <div class="block-head"><h2>4-Watch Causal Bode (PTB-XL F10)</h2></div>
            <div tabindex="0" role="region" aria-labelledby="bode-cap" class="table-wrap">
              <table>
                <caption id="bode-cap" class="sr-only">Smartwatch Bode retention</caption>
                <thead><tr><th>Device / Filter</th><th class="num">4L AUROC</th><th class="num">Adaptive</th><th class="num">Cov</th></tr></thead>
                <tbody id="ad-bode-tbody"></tbody>
              </table>
            </div>
          </div>
          <div class="block">
            <div class="block-head"><h2>NSTDB Motion Ladder (PTB-XL F10)</h2></div>
            <div tabindex="0" role="region" aria-labelledby="ladder-cap" class="table-wrap">
              <table>
                <caption id="ladder-cap" class="sr-only">Motion noise ladder</caption>
                <thead><tr><th>Condition</th><th class="num">4L AUROC</th><th class="num">Reg-A Cov</th><th class="num">RI Sens</th></tr></thead>
                <tbody id="ad-ladder-tbody"></tbody>
              </table>
            </div>
          </div>
        </div>
      </section>

      <!-- VIEW 5: MODEL DIFF -->
      <section id="view-diff" class="view" role="tabpanel">
        <header class="view-head">
          <div>
            <h1 id="df-title">Model Diff</h1>
            <div class="meta">Full metric comparison between the selected Baseline and Inspect releases in the sidebar.</div>
          </div>
          <div class="toolbar">
            <label>Filter
              <select id="df-filter">
                <option value="all">All Metrics</option>
                <option value="changed">Changed Only</option>
                <option value="watch">Regressions Only</option>
              </select>
            </label>
          </div>
        </header>

        <div class="block">
          <div tabindex="0" role="region" aria-labelledby="df-cap" class="table-wrap">
            <table>
              <caption id="df-cap" class="sr-only">Side-by-side release comparison</caption>
              <thead>
                <tr>
                  <th>Cohort / Device</th>
                  <th>Metric</th>
                  <th id="df-col-a" class="num">Baseline</th>
                  <th id="df-col-b" class="num">Candidate</th>
                  <th class="num">Delta</th>
                </tr>
              </thead>
              <tbody id="df-tbody"></tbody>
            </table>
          </div>
        </div>
      </section>

      <!-- VIEW 6: MODEL VERSIONS / PROVENANCE -->
      <section id="view-releases" class="view" role="tabpanel">
        <header class="view-head">
          <div>
            <h1>Model Version Ledger &amp; Provenance</h1>
            <div class="meta"><strong>Note:</strong> Version numbers below (<code>v2.0</code> - <code>v4.5</code>) are internal <strong>model-checkpoint iterations</strong> tracked over time and do <strong>not</strong> correspond 1:1 to tagged GitHub software releases, which are versioned separately on <a href="https://github.com/wsimmonds/smartwatch-cardiac-triage/releases" target="_blank" rel="noopener">GitHub Releases ↗</a>.</div>
          </div>
        </header>

        <div class="block">
          <div tabindex="0" role="region" aria-labelledby="rel-cap" class="table-wrap">
            <table>
              <caption id="rel-cap" class="sr-only">Model checkpoint provenance ledger</caption>
              <thead>
                <tr>
                  <th>Model</th>
                  <th>Date</th>
                  <th>Checkpoint Version String</th>
                  <th>Checkpoint SHA-256</th>
                  <th>Gates</th>
                  <th>Benchmarks</th>
                </tr>
              </thead>
              <tbody id="rel-tbody"></tbody>
            </table>
          </div>
        </div>
      </section>
    </main>
  </div>
  <script src="assets/app.js" defer></script>
</body>
</html>
"""

_STYLES_CSS = """:root {
  color-scheme: light dark;
  --bg: light-dark(#ffffff, #0d1117);
  --sidebar: light-dark(#f6f8fa, #161b22);
  --surface: light-dark(#ffffff, #0d1117);
  --surface-2: light-dark(#f6f8fa, #161b22);
  --border: light-dark(#d0d7de, #30363d);
  --text: light-dark(#1f2328, #e6edf3);
  --muted: light-dark(#656d76, #8b949e);
  --accent: light-dark(#0969da, #58a6ff);
  --good: light-dark(#1a7f37, #3fb950);
  --warn: light-dark(#9a6700, #d29922);
  --bad: light-dark(#cf222e, #f85149);
  --c-3l: light-dark(#6e7781, #8b949e);
  --c-ad: light-dark(#0969da, #58a6ff);
  --c-4l: light-dark(#1a7f37, #3fb950);
}

* { box-sizing: border-box; }
html, body { height: 100%; margin: 0; }
body {
  font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", system-ui, sans-serif;
  font-size: 13px;
  line-height: 1.45;
  background: var(--bg);
  color: var(--text);
}
.sr-only { position: absolute; width: 1px; height: 1px; overflow: hidden; clip: rect(0 0 0 0); white-space: nowrap; }

.shell { display: grid; grid-template-columns: 224px minmax(0, 1fr); min-height: 100vh; }

/* Left Sidebar */
.sidebar {
  position: sticky; top: 0; height: 100vh; display: flex; flex-direction: column;
  background: var(--sidebar); border-right: 1px solid var(--border); padding: 14px 12px; gap: 14px;
}
.brand-row { display: flex; align-items: center; justify-content: space-between; }
.brand-name { font-weight: 700; font-size: 14px; letter-spacing: -0.01em; }
.brand-sub { font-size: 11px; color: var(--muted); margin-top: 2px; }
.dot { width: 8px; height: 8px; border-radius: 50%; display: inline-block; background: var(--muted); }
.dot.pass { background: var(--good); }
.dot.warn { background: var(--warn); }
.dot.fail { background: var(--bad); }

.sb-selectors { display: grid; gap: 8px; padding-bottom: 12px; border-bottom: 1px solid var(--border); }
.sb-selectors label, .toolbar label { display: flex; flex-direction: column; gap: 3px; font-size: 11px; font-weight: 600; color: var(--muted); }
select {
  padding: 5px 8px; font-size: 12px; border-radius: 5px;
  border: 1px solid var(--border); background: var(--surface); color: var(--text);
}

.nav { display: flex; flex-direction: column; gap: 2px; }
.nav-btn {
  appearance: none; border: 0; background: transparent; color: var(--text);
  text-align: left; padding: 7px 10px; border-radius: 6px; font-size: 13px; font-weight: 500;
  cursor: pointer;
}
.nav-btn:hover { background: color-mix(in srgb, var(--text) 6%, transparent); }
.nav-btn.active {
  background: color-mix(in srgb, var(--accent) 12%, transparent);
  color: var(--accent); font-weight: 600;
}

.sb-footer { margin-top: auto; padding-top: 12px; border-top: 1px solid var(--border); display: flex; flex-direction: column; gap: 6px; font-size: 12px; }
.sb-footer a { color: var(--accent); text-decoration: none; }
.sb-footer a:hover { text-decoration: underline; }
.disclaimer { font-size: 11px; color: var(--muted); line-height: 1.35; margin-top: 4px; }

/* Main Workspace */
.main { padding: 18px 24px 36px; max-width: 1260px; width: 100%; }
.view { display: none; }
.view.active { display: block; }

.view-head {
  display: flex; flex-wrap: wrap; justify-content: space-between; align-items: baseline;
  gap: 10px; padding-bottom: 12px; margin-bottom: 14px; border-bottom: 1px solid var(--border);
}
h1 { margin: 0; font-size: 17px; font-weight: 700; letter-spacing: -0.01em; }
h2 { margin: 0; font-size: 13px; font-weight: 700; }
.meta { font-size: 12px; color: var(--muted); font-weight: 400; }
.meta a { color: var(--accent); text-decoration: none; }
.meta a:hover { text-decoration: underline; }
.intro-strip {
  margin-bottom: 14px; padding: 8px 12px; border: 1px solid var(--border); border-left: 3px solid var(--accent);
  border-radius: 5px; background: var(--surface-2); font-size: 12px; color: var(--text); line-height: 1.45;
}
.intro-strip a { color: var(--accent); text-decoration: none; font-weight: 500; }
.intro-strip a:hover { text-decoration: underline; }

.block { margin-bottom: 16px; border: 1px solid var(--border); border-radius: 6px; background: var(--surface); padding: 12px 14px; }
.block-head { display: flex; justify-content: space-between; align-items: baseline; gap: 8px; margin-bottom: 10px; }
.split-2 { display: grid; grid-template-columns: repeat(auto-fit, minmax(320px, 1fr)); gap: 14px; }
.grid-3 { display: grid; grid-template-columns: repeat(auto-fit, minmax(300px, 1fr)); gap: 12px; }
.subchart { border: 1px solid var(--border); border-radius: 5px; padding: 9px 10px; background: var(--surface); }
.subchart-title { font-size: 11.5px; font-weight: 600; color: var(--muted); margin-bottom: 4px; }
.chart-area-xs { width: 100%; min-height: 165px; overflow-x: auto; }
.cite-list { display: grid; gap: 10px; font-size: 12px; }
.cite-item { border-left: 2px solid var(--accent); padding-left: 10px; }
.cite-item a { color: var(--accent); text-decoration: none; }
.cite-item a:hover { text-decoration: underline; }

.toolbar { display: flex; flex-wrap: wrap; gap: 10px; align-items: flex-end; margin-bottom: 10px; }

/* Inline gates & lists */
.gate-inline { font-size: 12px; font-weight: 600; font-family: ui-monospace, SFMono-Regular, Menlo, monospace; }
.gate-inline.pass { color: var(--good); }
.gate-inline.warn { color: var(--warn); }
.gate-inline.fail { color: var(--bad); }

.gates-row { display: flex; flex-wrap: wrap; gap: 8px 14px; font-size: 12px; font-variant-numeric: tabular-nums; }
.gate-item { display: inline-flex; align-items: center; gap: 5px; }

.compact-list { margin: 0; padding-left: 16px; font-size: 12.5px; }
.compact-list li { margin-bottom: 4px; font-variant-numeric: tabular-nums; }

/* Dense accessible responsive tables */
.table-wrap { overflow: auto; max-inline-size: 100%; max-block-size: min(560px, 75vh); container-type: inline-size; }
table { width: 100%; border-collapse: separate; border-spacing: 0; font-size: 12.5px; font-variant-numeric: tabular-nums; }
thead { position: sticky; inset-block-start: 0; z-index: 2; }
th, td { padding: 6px 9px; text-align: left; border-bottom: 1px solid var(--border); white-space: nowrap; }
th.num, td.num { text-align: right; }
thead th { background: var(--surface-2); color: var(--muted); font-size: 11px; font-weight: 600; text-transform: uppercase; letter-spacing: 0.03em; }
tbody th { position: sticky; inset-inline-start: 0; background: var(--surface); font-weight: 600; z-index: 1; }
tbody tr:hover td, tbody tr:hover th { background: var(--surface-2); }
code { font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 11.5px; }

.d { font-size: 11px; margin-left: 4px; font-family: ui-monospace, SFMono-Regular, Menlo, monospace; }
.pos { color: var(--good); }
.neg { color: var(--bad); }
.neu { color: var(--muted); }

.chart-area { width: 100%; min-height: 260px; overflow-x: auto; }
.chart-area-sm { width: 100%; min-height: 210px; overflow-x: auto; }
.legend { display: flex; flex-wrap: wrap; gap: 14px; margin-top: 6px; font-size: 11.5px; color: var(--muted); }
.legend-item { display: inline-flex; align-items: center; gap: 5px; }
.swatch { width: 12px; height: 3px; display: inline-block; border-radius: 1px; }

@media (max-width: 820px) {
  .shell { grid-template-columns: 1fr; }
  .sidebar { position: static; height: auto; border-right: 0; border-bottom: 1px solid var(--border); }
  .nav { flex-direction: row; flex-wrap: wrap; }
  .sb-selectors { grid-template-columns: 1fr 1fr; }
  .main { padding: 14px; }
}

@container (width < 560px) {
  table, thead, tbody, tr, th, td { display: block; white-space: normal; text-align: left !important; }
  thead { display: none; }
  tr { margin-block-end: 10px; border: 1px solid var(--border); border-radius: 6px; }
  tbody th { position: sticky; inset-block-start: 0; z-index: 2; background: var(--surface-2); }
  td::before { content: attr(data-label) ": "; font-weight: 600; color: var(--muted); }
}
"""

_APP_JS = """(async function () {
  const resp = await fetch("data/evidence.json");
  const ledger = await resp.json();
  const releases = ledger.releases || [];
  if (!releases.length) return;

  const COHORT_LABELS = {
    ptbxl_f10: "PTB-XL F10 (DE)",
    mimic_f9: "MIMIC F9 (Boston)",
    georgia_10k: "Georgia 10k (STE)",
    georgia_10k_terr_isch: "Georgia 10k (Terr-Isch)",
    chapman_45k: "Chapman 45k (CN)",
    mimic_f9_boston: "MIMIC F9 (Boston)",
    ptbxl_germany: "PTB-XL F10 (DE)",
    georgia_atlanta: "Georgia G12EC",
    chapman_china: "Chapman-Shaoxing",
  };
  const NOISE_LABELS = {
    clean_hospital: "Clean Hospital",
    apple_watch_s9_12db: "Watch S9 (+12 dB)",
    apple_watch_s9_6db: "Watch S9 (+6 dB)",
  };

  const fmt = (v, d = 4, suf = "") => (v == null || Number.isNaN(v) ? "—" : Number(v).toFixed(d) + suf);
  const deltaSpan = (vCurr, vBase, d = 4, suf = "", higherIsBetter = true) => {
    if (vCurr == null || vBase == null) return "";
    const diff = Number(vCurr) - Number(vBase);
    if (Math.abs(diff) < Math.pow(10, -(d + 1))) return `<span class="d neu">0</span>`;
    const cls = (diff > 0) === higherIsBetter ? "pos" : "neg";
    return `<span class="d ${cls}">${diff > 0 ? "+" : ""}${diff.toFixed(d)}${suf}</span>`;
  };
  const cellVal = (vCurr, vBase, d = 4, suf = "", hib = true) => `${fmt(vCurr, d, suf)}${deltaSpan(vCurr, vBase, d, "", hib)}`;

  // Global sidebar release selectors
  const selCurr = document.getElementById("global-curr");
  const selBase = document.getElementById("global-base");
  releases.forEach((r, idx) => {
    selCurr.add(new Option(r.release_tag + (r.is_current ? " (latest)" : ""), String(idx)));
    selBase.add(new Option(r.release_tag, String(idx)));
  });
  selCurr.value = String(releases.length - 1);
  selBase.value = String(Math.max(0, releases.length - 2));

  const getCurr = () => releases[Number(selCurr.value)] || releases[releases.length - 1];
  const getBase = () => {
    const c = Number(selCurr.value), b = Number(selBase.value);
    return b === c ? null : releases[b];
  };

  // URL hash state sync (survives refresh + supports browser Back/Forward + deep links)
  const validViews = new Set(["overview", "virtual-trial", "scenarios", "trends", "adaptive", "diff", "releases"]);
  function readHashState() {
    const raw = (window.location.hash || "").replace(/^#/, "");
    const [vPart, qPart] = raw.split("?");
    const params = new URLSearchParams(qPart || "");
    const view = validViews.has(vPart) ? vPart : "overview";
    return { view, currTag: params.get("curr"), baseTag: params.get("base") };
  }
  function writeHashState(view, replace = false) {
    const cTag = getCurr()?.release_tag || "";
    const bTag = releases[Number(selBase.value)]?.release_tag || "";
    const qs = new URLSearchParams();
    if (cTag) qs.set("curr", cTag);
    if (bTag) qs.set("base", bTag);
    const nextHash = `#${view}?${qs.toString()}`;
    if (window.location.hash !== nextHash) {
      if (replace) window.history.replaceState(null, "", nextHash);
      else window.history.pushState(null, "", nextHash);
    }
  }

  let activeView = "overview";
  const navBtns = [...document.querySelectorAll(".nav-btn")];
  const views = [...document.querySelectorAll(".view")];
  function setView(name, { pushHash = true } = {}) {
    activeView = validViews.has(name) ? name : "overview";
    navBtns.forEach((b) => {
      const on = b.dataset.view === activeView;
      b.classList.toggle("active", on);
      b.setAttribute("aria-selected", String(on));
    });
    views.forEach((v) => v.classList.toggle("active", v.id === `view-${activeView}`));
    if (pushHash) writeHashState(activeView, false);
  }
  navBtns.forEach((b) => b.addEventListener("click", () => setView(b.dataset.view)));

  function applyHashFromUrl() {
    const st = readHashState();
    if (st.currTag) {
      const idx = releases.findIndex((r) => r.release_tag === st.currTag);
      if (idx >= 0) selCurr.value = String(idx);
    }
    if (st.baseTag) {
      const idx = releases.findIndex((r) => r.release_tag === st.baseTag);
      if (idx >= 0) selBase.value = String(idx);
    }
    setView(st.view, { pushHash: false });
  }
  window.addEventListener("hashchange", () => { applyHashFromUrl(); renderAll(); });
  window.addEventListener("popstate", () => { applyHashFromUrl(); renderAll(); });

  // --- VIEW 1: OVERVIEW ---
  function renderOverview() {
    const curr = getCurr(), base = getBase();
    const gs = (curr.safety_gates?.overall || "WARN").toLowerCase();
    document.getElementById("sb-gate-dot").className = `dot ${gs}`;
    document.getElementById("sb-sub").textContent = `${curr.release_tag} · ${(curr.checkpoint_sha256 || "").slice(0, 10)}`;
    const repoUrl = `https://github.com/${ledger.repo_slug || "wsimmonds/smartwatch-cardiac-triage"}`;
    document.getElementById("sb-repo-link").href = repoUrl;
    document.getElementById("sb-release-link").href = `${repoUrl}/releases`;

    document.getElementById("ov-title").textContent = `${curr.release_tag} Overview`;
    document.getElementById("ov-meta").textContent =
      `${curr.date || "local"} · ${curr.model_version || ""} · SHA ${(curr.checkpoint_sha256 || "n/a").slice(0, 16)}`;
    const gsEl = document.getElementById("ov-gate-summary");
    gsEl.textContent = `GATES: ${gs.toUpperCase()}`;
    gsEl.className = `gate-inline ${gs}`;
    document.getElementById("ov-delta-note").textContent = base ? `inline Δ vs ${base.release_tag}` : "no baseline selected";

    const cohorts = ["ptbxl_f10", "mimic_f9", "georgia_10k", "georgia_10k_terr_isch", "chapman_45k"];
    document.getElementById("ov-cohort-tbody").innerHTML = cohorts.map((ck) => {
      const c = curr.clinical_eval?.cohorts?.[ck] || {};
      const b = base?.clinical_eval?.cohorts?.[ck] || {};
      return `<tr>
        <th>${COHORT_LABELS[ck]}</th>
        <td class="num" data-label="3L">${cellVal(c.auroc_3l, b.auroc_3l, 4)}</td>
        <td class="num" data-label="Adaptive"><strong>${fmt(c.auroc_adaptive, 4)}</strong>${deltaSpan(c.auroc_adaptive, b.auroc_adaptive, 4)}</td>
        <td class="num" data-label="4L">${cellVal(c.auroc_4l, b.auroc_4l, 4)}</td>
        <td class="num" data-label="Scans">${fmt(c.avg_scans, 2)}</td>
        <td class="num" data-label="Cov">${cellVal(c.cov_pct, b.cov_pct, 1, "%")}</td>
        <td class="num" data-label="Clear T-">${cellVal(c.clear_t_minus_pct, b.clear_t_minus_pct, 1, "%")}</td>
        <td class="num" data-label="Norm T-">${cellVal(c.norm_t_minus_pct, b.norm_t_minus_pct, 1, "%")}</td>
        <td class="num" data-label="BER">${cellVal(c.ber_auroc, b.ber_auroc, 4)}</td>
      </tr>`;
    }).join("");

    // Safety gates inline row
    document.getElementById("ov-gates").innerHTML = (curr.safety_gates?.checks || []).map((chk) => {
      const st = chk.status.toLowerCase();
      return `<span class="gate-item"><span class="dot ${st}"></span><strong>${chk.label}:</strong> ${chk.value == null ? "n/a" : chk.value + "%"} <span class="meta">(${chk.threshold})</span></span>`;
    }).join("");

    // Wins / Watch items from precomputed release diff for curr
    const diff = ledger.release_diffs?.[curr.release_tag];
    const renderList = (id, arr, empty) => {
      const ul = document.getElementById(id);
      if (!arr || !arr.length) { ul.innerHTML = `<li class="meta">${empty}</li>`; return; }
      ul.innerHTML = arr.map((it) => {
        const d = it.unit.includes("pp") ? 1 : 4;
        const cls = it.direction === "win" ? "pos" : "neg";
        return `<li>${it.label}: ${fmt(it.prev, d)} → <strong>${fmt(it.curr, d)}</strong> <span class="${cls}">(${it.delta > 0 ? "+" : ""}${fmt(it.delta, d, it.unit)})</span></li>`;
      }).join("");
    };
    document.getElementById("ov-wins-pair").textContent = diff ? `(${diff.from_tag} → ${diff.to_tag})` : "";
    document.getElementById("ov-watch-pair").textContent = diff ? `(${diff.from_tag} → ${diff.to_tag})` : "";
    renderList("ov-wins", diff?.wins, "No material wins above threshold.");
    renderList("ov-watch", diff?.watch_items, "No material regressions above threshold.");

    // Full-history 6-panel clinical evolution grid on Overview (beyond AUROC)
    const vtNoise = document.getElementById("ov-vt-noise").value;
    const vtArm = document.getElementById("ov-vt-arm").value;
    const vtCohorts = [
      ["MIMIC F9", "mimic_f9_boston", "#1a7f37"],
      ["PTB-XL F10", "ptbxl_germany", "#0969da"],
      ["Georgia", "georgia_atlanta", "#9a6700"],
      ["Chapman", "chapman_china", "#8250df"],
    ];
    const vtSeries = (field) => vtCohorts.map(([name, key, color]) => ({
      name,
      color,
      vals: releases.map((r) => r.virtual_trial?.[key]?.[vtNoise]?.[vtArm]?.[field] ?? null),
    }));
    const vMarker = vtArm === "always_3l" ? { tag: "v2.6", label: "4L / Adaptive" } : null;

    renderMiniLineChart(
      "ov-c-auroc",
      "ov-l-auroc",
      releases,
      [
        { name: "PTB-XL", color: "#0969da", vals: releases.map((r) => r.clinical_eval?.cohorts?.ptbxl_f10?.auroc_adaptive ?? null) },
        { name: "MIMIC", color: "#1a7f37", vals: releases.map((r) => r.clinical_eval?.cohorts?.mimic_f9?.auroc_adaptive ?? null) },
        { name: "Chapman", color: "#8250df", vals: releases.map((r) => r.clinical_eval?.cohorts?.chapman_45k?.auroc_adaptive ?? null) },
        { name: "Georgia", color: "#9a6700", vals: releases.map((r) => r.clinical_eval?.cohorts?.georgia_10k?.auroc_adaptive ?? null) },
      ],
      4,
      { trimLeading: true },
    );
    renderMiniLineChart("ov-c-s959", "ov-l-s959", releases, vtSeries("sens_95_9"), 1, { refLine: 93.2, refLabel: "Salinas 93.2%", suffix: "%", trimLeading: true, vMarker });
    renderMiniLineChart("ov-c-s941", "ov-l-s941", releases, vtSeries("sens_94_1"), 1, { refLine: 86.6, refLabel: "Salinas 86.6%", suffix: "%", trimLeading: true, vMarker });
    renderMiniLineChart("ov-c-fa", "ov-l-fa", releases, vtSeries("fa"), 2, { suffix: "%", trimLeading: true, vMarker });
    renderMiniLineChart(
      "ov-c-norm",
      "ov-l-norm",
      releases,
      [
        { name: "MIMIC", color: "#1a7f37", vals: releases.map((r) => r.clinical_eval?.cohorts?.mimic_f9?.norm_t_minus_pct ?? null) },
        { name: "PTB-XL", color: "#0969da", vals: releases.map((r) => r.clinical_eval?.cohorts?.ptbxl_f10?.norm_t_minus_pct ?? null) },
        { name: "Georgia", color: "#9a6700", vals: releases.map((r) => r.clinical_eval?.cohorts?.georgia_10k?.norm_t_minus_pct ?? null) },
        { name: "Chapman", color: "#8250df", vals: releases.map((r) => r.clinical_eval?.cohorts?.chapman_45k?.norm_t_minus_pct ?? null) },
      ],
      1,
      { suffix: "%", trimLeading: true },
    );
    renderMiniLineChart(
      "ov-c-bode",
      "ov-l-bode",
      releases,
      [
        { name: "Apple S9", color: "#0969da", vals: releases.map((r) => r.clinical_eval?.watch_bode?.applewatch_serie9?.auroc_4l ?? null) },
        { name: "Galaxy W6", color: "#1a7f37", vals: releases.map((r) => r.clinical_eval?.watch_bode?.samsunggalaxy6?.auroc_4l ?? null) },
        { name: "Withings", color: "#8250df", vals: releases.map((r) => r.clinical_eval?.watch_bode?.withingsscanwatch?.auroc_4l ?? null) },
        { name: "MIMIC BER", color: "#9a6700", vals: releases.map((r) => r.clinical_eval?.cohorts?.mimic_f9?.ber_auroc ?? null) },
      ],
      4,
      { trimLeading: true },
    );
  }

  function renderMiniLineChart(boxId, legId, relsIn, seriesIn, dec, opts = {}) {
    const box = document.getElementById(boxId);
    let rels = relsIn, series = seriesIn;
    if (opts.trimLeading) {
      let firstIdx = rels.length;
      for (const s of series) {
        const idx = s.vals.findIndex((v) => v != null);
        if (idx >= 0 && idx < firstIdx) firstIdx = idx;
      }
      if (firstIdx > 0 && firstIdx < rels.length) {
        rels = rels.slice(firstIdx);
        series = series.map((s) => ({ ...s, vals: s.vals.slice(firstIdx) }));
      }
    }
    const flat = series.flatMap((s) => s.vals).filter((v) => v != null);
    if (!flat.length) { box.innerHTML = `<p class="meta">No data.</p>`; return; }
    const W = 380, H = 160, pl = 44, pr = 14, pt = 14, pb = 24;
    const allVals = opts.refLine != null ? [...flat, opts.refLine] : flat;
    let ymin = Math.min(...allVals), ymax = Math.max(...allVals);
    const pad = (ymax - ymin) * 0.16 || (Math.abs(ymax) * 0.05 || 0.01);
    ymin -= pad; ymax += pad;
    const xAt = (i) => rels.length === 1 ? (pl + W - pr) / 2 : pl + (i / (rels.length - 1)) * (W - pl - pr);
    const yAt = (v) => pt + (1 - (v - ymin) / (ymax - ymin)) * (H - pt - pb);
    const suf = opts.suffix || "";
    let svg = "";
    for (let g = 0; g <= 3; g++) {
      const val = ymin + (g / 3) * (ymax - ymin), y = yAt(val);
      svg += `<line x1="${pl}" y1="${y}" x2="${W - pr}" y2="${y}" stroke="var(--border)" stroke-dasharray="2,3"/>` +
             `<text x="${pl - 5}" y="${y + 3}" text-anchor="end" fill="var(--muted)" font-size="9.5">${val.toFixed(dec === 4 ? 3 : dec)}${suf}</text>`;
    }
    if (opts.vMarker && opts.vMarker.tag) {
      const mIdx = rels.findIndex((r) => r.release_tag === opts.vMarker.tag);
      if (mIdx > 0) {
        const xm = xAt(mIdx);
        svg += `<line x1="${xm}" y1="${pt}" x2="${xm}" y2="${H - pb}" stroke="var(--accent)" stroke-width="1.2" stroke-dasharray="3,3" opacity="0.8"/>` +
               `<text x="${xm + 3}" y="${pt + 8}" text-anchor="start" fill="var(--accent)" font-size="8.5" font-weight="600">${opts.vMarker.label || opts.vMarker.tag}</text>`;
      }
    }
    if (opts.refLine != null) {
      const yr = yAt(opts.refLine);
      svg += `<line x1="${pl}" y1="${yr}" x2="${W - pr}" y2="${yr}" stroke="var(--bad)" stroke-width="1.2" stroke-dasharray="4,3"/>` +
             `<text x="${W - pr - 2}" y="${yr - 3}" text-anchor="end" fill="var(--bad)" font-size="9" font-weight="600">${opts.refLabel || opts.refLine}</text>`;
    }
    svg += rels.map((r, i) => `<text x="${xAt(i)}" y="${H - 7}" text-anchor="middle" fill="var(--muted)" font-size="${rels.length > 9 ? 8.2 : 9.5}" font-weight="600">${r.release_tag}</text>`).join("");
    for (const s of series) {
      const pts = s.vals.map((v, i) => (v != null ? [xAt(i), yAt(v), v, rels[i].release_tag] : null)).filter(Boolean);
      if (pts.length > 1) svg += `<path d="${pts.map((p, k) => `${k ? "L" : "M"}${p[0].toFixed(1)},${p[1].toFixed(1)}`).join(" ")}" fill="none" stroke="${s.color}" stroke-width="1.9"/>`;
      for (const p of pts) svg += `<circle cx="${p[0].toFixed(1)}" cy="${p[1].toFixed(1)}" r="3.2" fill="${s.color}" stroke="var(--surface)" stroke-width="1.1"><title>${s.name} · ${p[3]}: ${p[2].toFixed(dec)}${suf}</title></circle>`;
    }
    box.innerHTML = `<svg viewBox="0 0 ${W} ${H}" width="100%" height="${H}">${svg}</svg>`;
    document.getElementById(legId).innerHTML = series.map((s) => `<span class="legend-item"><span class="swatch" style="background:${s.color}"></span>${s.name}</span>`).join("");
  }

  // --- VIEW 2: VIRTUAL TRIAL ---
  const vtArm = document.getElementById("vt-arm");
  function renderVirtualTrial() {
    const curr = getCurr(), base = getBase(), arm = vtArm.value;
    const rows = [];
    for (const ck of ["mimic_f9_boston", "ptbxl_germany", "georgia_atlanta", "chapman_china"]) {
      for (const nk of ["clean_hospital", "apple_watch_s9_12db", "apple_watch_s9_6db"]) {
        const c = curr.virtual_trial?.[ck]?.[nk]?.[arm] || {};
        const b = base?.virtual_trial?.[ck]?.[nk]?.[arm] || {};
        rows.push(`<tr>
          <th>${COHORT_LABELS[ck]}</th>
          <td data-label="Noise">${NOISE_LABELS[nk]}</td>
          <td class="num" data-label="AUROC"><strong>${fmt(c.auroc, 4)}</strong>${deltaSpan(c.auroc, b.auroc, 4)}</td>
          <td class="num" data-label="Sens@95.9%">${cellVal(c.sens_95_9, b.sens_95_9, 1, "%")}</td>
          <td class="num" data-label="Sens@94.1%">${cellVal(c.sens_94_1, b.sens_94_1, 1, "%")}</td>
          <td class="num" data-label="Cov">${cellVal(c.cov, b.cov, 1, "%")}</td>
          <td class="num" data-label="T?">${cellVal(c.tq, b.tq, 1, "%", false)}</td>
          <td class="num" data-label="FA">${cellVal(c.fa, b.fa, 2, "%", false)}</td>
          <td class="num" data-label="Ctrl T-">${cellVal(c.ctrl_t_minus, b.ctrl_t_minus, 1, "%")}</td>
        </tr>`);
      }
    }
    document.getElementById("vt-tbody").innerHTML = rows.join("");
  }

  // --- VIEW 2b: CLINICAL SCENARIOS ---
  function renderScenarios() {
    const curr = getCurr(), base = getBase();
    const scMap = curr.scenarios || {};
    const bMap = base?.scenarios || {};
    document.getElementById("sc-delta-note").textContent = base ? `inline Δ vs ${base.release_tag}` : "";
    const keys = Object.keys(scMap);
    document.getElementById("sc-tbody").innerHTML = keys.map((sk) => {
      const s = scMap[sk], sb = bMap[sk];
      const b = s.base, bb = sb?.base;
      const lo = s.sensitivity_lo, hi = s.sensitivity_hi;
      return `<tr>
        <th>${s.name} <span class="meta">(${s.country})</span></th>
        <td class="num" data-label="Prev">${b.prevalence_pct.toFixed(1)}% <span class="meta">(${lo.prevalence_pct}-${hi.prevalence_pct}%)</span></td>
        <td class="num" data-label="T+"><strong>${b.t_plus_total.toFixed(1)}</strong> <span class="meta">(${b.t_plus_true_acs.toFixed(1)} / ${b.t_plus_false_alert.toFixed(1)})</span></td>
        <td class="num" data-label="PPV">${cellVal(b.ppv_t_plus_pct, bb?.ppv_t_plus_pct, 1, "%")}</td>
        <td class="num" data-label="T?">${b.t_q_total.toFixed(1)}</td>
        <td class="num" data-label="T-">${cellVal(b.t_minus_total, bb?.t_minus_total, 1)} <span class="meta">(${b.t_minus_missed_acs.toFixed(2)} miss)</span></td>
        <td class="num" data-label="NPV"><strong>${fmt(b.npv_t_minus_pct, 2, "%")}</strong></td>
      </tr>`;
    }).join("");

    const scCols = [["us_ed_intake", "US ED (5.1%)", "#0969da"], ["uk_nhs_999_home", "UK 999 (8.0%)", "#1a7f37"], ["lmic_india_ems", "India LMIC (12.0%)", "#8250df"]];
    renderMiniLineChart("sc-c-ppv", "sc-l-ppv", releases, scCols.map(([k, n, col]) => ({
      name: n, color: col, vals: releases.map((r) => r.scenarios?.[k]?.base?.ppv_t_plus_pct ?? null),
    })), 1, { suffix: "%", trimLeading: true });
    renderMiniLineChart("sc-c-npv", "sc-l-npv", releases, scCols.map(([k, n, col]) => ({
      name: n, color: col, vals: releases.map((r) => r.scenarios?.[k]?.base?.npv_t_minus_pct ?? null),
    })), 2, { suffix: "%", trimLeading: true });
    renderMiniLineChart("sc-c-clear", "sc-l-clear", releases, scCols.map(([k, n, col]) => ({
      name: n, color: col, vals: releases.map((r) => r.scenarios?.[k]?.base?.t_minus_total ?? null),
    })), 1, { trimLeading: true });
    renderMiniLineChart("sc-c-miss", "sc-l-miss", releases, scCols.map(([k, n, col]) => ({
      name: n, color: col, vals: releases.map((r) => r.scenarios?.[k]?.base?.t_minus_missed_acs ?? null),
    })), 2, { trimLeading: true });

    document.getElementById("sc-citations").innerHTML = keys.map((sk) => {
      const s = scMap[sk];
      const rt = s.response_time_model;
      const rtLine = rt
        ? `<div><strong>Theoretical Response-Time Model:</strong> Upgrading T+ (${rt.priority_queue_share_pct}% of callers) from Cat 2 (${rt.baseline_wait_min}m mean / ${rt.peak_wait_min}m winter) toward Cat 1 (${rt.priority_wait_min}m) saves ~<strong>${rt.t_plus_time_saved_mean_min}m</strong> (~<strong>${rt.t_plus_time_saved_peak_min}m</strong> winter peak) for true T+ ACS; T- stays standard Cat 2 (never cancels ambulance).</div>`
        : "";
      const cohList = (s.source_cohorts || []).join(" + ");
      const byC = s.by_cohort || {};
      const rangeLine = Object.keys(byC).length > 1
        ? `<div class="meta">Cohort breakdown — ${Object.entries(byC).map(([ck, v]) => `<code>${ck}</code>: PPV ${v.ppv_t_plus_pct}%, Clear ${v.t_minus_total}/1k, Missed ${v.t_minus_missed_acs}/1k (NPV ${v.npv_t_minus_pct}%)`).join(" · ")}</div>`
        : "";
      return `<div class="cite-item">
        <div><strong>${s.name}</strong> · Source mean: <code>${cohList}</code></div>
        <div class="meta">${s.citation_short} · <a href="${s.citation_doi_or_url}" target="_blank" rel="noopener">Primary Source ↗</a></div>
        ${rangeLine}
        <div>${s.methodology_note}</div>
        ${rtLine}
      </div>`;
    }).join("");
  }

  // --- VIEW 3: TRENDS ---
  const trSrc = document.getElementById("tr-source");
  const trCoh = document.getElementById("tr-cohort");
  const trNoise = document.getElementById("tr-noise");
  const trNoiseWrap = document.getElementById("tr-noise-wrap");
  const trArm = document.getElementById("tr-arm");
  const trArmWrap = document.getElementById("tr-arm-wrap");
  const trMet = document.getElementById("tr-metric");
  const trY = document.getElementById("tr-ymode");
  const trWin = document.getElementById("tr-window");

  function syncTrendControls() {
    const src = trSrc.value;
    trNoiseWrap.style.display = src === "virtual_trial" ? "flex" : "none";
    trCoh.innerHTML = "";
    trMet.innerHTML = "";
    if (src === "clinical_eval") {
      trCoh.add(new Option("All Cohorts", "__all__"));
      for (const k of ["ptbxl_f10", "mimic_f9", "georgia_10k", "georgia_10k_terr_isch", "chapman_45k"]) trCoh.add(new Option(COHORT_LABELS[k], k));
      trMet.add(new Option("AUROC (3L / Adaptive / 4L)", "auroc_arms"));
      trMet.add(new Option("Pure-Normal Clear T- (%)", "norm_t_minus_pct"));
      trMet.add(new Option("All-Ctrl Clear T- (%)", "clear_t_minus_pct"));
      trMet.add(new Option("Regime-A Coverage (%)", "cov_pct"));
      trMet.add(new Option("BER Stage-2 AUROC", "ber_auroc"));
    } else if (src === "virtual_trial") {
      trCoh.add(new Option("All Cohorts", "__all__"));
      for (const k of ["mimic_f9_boston", "ptbxl_germany", "georgia_atlanta", "chapman_china"]) trCoh.add(new Option(COHORT_LABELS[k], k));
      trMet.add(new Option("AUROC (3L / Adaptive / 4L)", "auroc"));
      trMet.add(new Option("Sens @ 95.9% Spec (%)", "sens_95_9"));
      trMet.add(new Option("Sens @ 94.1% Spec (%)", "sens_94_1"));
      trMet.add(new Option("Ctrl Safe T- (%)", "ctrl_t_minus"));
      trMet.add(new Option("3Z False Alert (%)", "fa"));
    } else {
      trCoh.add(new Option("All Smartwatches", "__all__"));
      const bode = releases[releases.length - 1].clinical_eval?.watch_bode || {};
      for (const k of Object.keys(bode)) trCoh.add(new Option(bode[k].label || k, k));
      trMet.add(new Option("4L & Adaptive AUROC", "bode_auroc"));
    }
  }

  function renderTrends() {
    const vis = trWin.value === "last3" ? releases.slice(-3) : (trWin.value === "last5" ? releases.slice(-5) : releases);
    const src = trSrc.value, ck = trCoh.value, mk = trMet.value, nk = trNoise.value, ak = trArm.value;
    const isAll = ck === "__all__";
    trArmWrap.style.display = (isAll && (src === "virtual_trial" || (src === "clinical_eval" && mk === "auroc_arms"))) ? "flex" : "none";

    const PAL = ["#0969da", "#1a7f37", "#9a6700", "#8250df", "#cf222e"];
    let series = [];
    if (src === "clinical_eval") {
      if (isAll) {
        const armField = ak === "always_3l" ? "auroc_3l" : (ak === "fixed_4l" ? "auroc_4l" : "auroc_adaptive");
        const field = mk === "auroc_arms" ? armField : mk;
        const cList = ["ptbxl_f10", "mimic_f9", "georgia_10k", "georgia_10k_terr_isch", "chapman_45k"];
        series = cList.map((k, idx) => ({
          name: COHORT_LABELS[k],
          color: PAL[idx % PAL.length],
          vals: vis.map((r) => r.clinical_eval?.cohorts?.[k]?.[field] ?? null),
        }));
      } else {
        series = mk === "auroc_arms" ? [
          { name: "Always 3L", color: "var(--c-3l)", vals: vis.map((r) => r.clinical_eval?.cohorts?.[ck]?.auroc_3l ?? null) },
          { name: "Adaptive 3→4L", color: "var(--c-ad)", vals: vis.map((r) => r.clinical_eval?.cohorts?.[ck]?.auroc_adaptive ?? null) },
          { name: "Always 4L", color: "var(--c-4l)", vals: vis.map((r) => r.clinical_eval?.cohorts?.[ck]?.auroc_4l ?? null) },
        ] : [{ name: trMet.selectedOptions[0].text, color: "var(--c-ad)", vals: vis.map((r) => r.clinical_eval?.cohorts?.[ck]?.[mk] ?? null) }];
      }
    } else if (src === "virtual_trial") {
      if (isAll) {
        const cList = ["mimic_f9_boston", "ptbxl_germany", "georgia_atlanta", "chapman_china"];
        series = cList.map((k, idx) => ({
          name: COHORT_LABELS[k],
          color: PAL[idx % PAL.length],
          vals: vis.map((r) => r.virtual_trial?.[k]?.[nk]?.[ak]?.[mk] ?? null),
        }));
      } else {
        series = [
          { name: "Always 3L", color: "var(--c-3l)", vals: vis.map((r) => r.virtual_trial?.[ck]?.[nk]?.always_3l?.[mk] ?? null) },
          { name: "Adaptive 3→4L", color: "var(--c-ad)", vals: vis.map((r) => r.virtual_trial?.[ck]?.[nk]?.monotonic_3to4l?.[mk] ?? null) },
          { name: "Fixed 4L", color: "var(--c-4l)", vals: vis.map((r) => r.virtual_trial?.[ck]?.[nk]?.fixed_4l?.[mk] ?? null) },
        ];
      }
    } else {
      const bode = releases[releases.length - 1].clinical_eval?.watch_bode || {};
      if (isAll) {
        series = Object.keys(bode).map((k, idx) => ({
          name: bode[k].label || k,
          color: PAL[idx % PAL.length],
          vals: vis.map((r) => r.clinical_eval?.watch_bode?.[k]?.auroc_4l ?? null),
        }));
      } else {
        series = [
          { name: "Adaptive 3→4L", color: "var(--c-ad)", vals: vis.map((r) => r.clinical_eval?.watch_bode?.[ck]?.auroc_adaptive ?? null) },
          { name: "Always 4L", color: "var(--c-4l)", vals: vis.map((r) => r.clinical_eval?.watch_bode?.[ck]?.auroc_4l ?? null) },
        ];
      }
    }

    // Auto-trim leading versions where all series are null so the X-axis adapts cleanly
    let firstIdx = vis.length;
    for (const s of series) {
      const idx = s.vals.findIndex((v) => v != null);
      if (idx >= 0 && idx < firstIdx) firstIdx = idx;
    }
    const visTrim = firstIdx > 0 && firstIdx < vis.length ? vis.slice(firstIdx) : vis;
    if (firstIdx > 0 && firstIdx < vis.length) {
      series = series.map((s) => ({ ...s, vals: s.vals.slice(firstIdx) }));
    }

    if (trY.value === "delta") {
      series = series.map((s) => {
        const b0 = s.vals.find((v) => v != null);
        return { ...s, vals: s.vals.map((v) => (v != null && b0 != null ? v - b0 : null)) };
      });
    } else if (trY.value === "error") {
      series = series.map((s) => ({ ...s, vals: s.vals.map((v) => (v != null && v <= 1.0 ? 1.0 - v : v)) }));
    }

    const box = document.getElementById("tr-chart");
    const flat = series.flatMap((s) => s.vals).filter((v) => v != null);
    if (!flat.length) { box.innerHTML = `<p class="meta">No data.</p>`; return; }

    const W = 880, H = 250, pl = 58, pr = 24, pt = 18, pb = 32;
    let ymin = Math.min(...flat), ymax = Math.max(...flat);
    const pad = (ymax - ymin) * 0.18 || (Math.abs(ymax) * 0.05 || 0.01);
    ymin -= pad; ymax += pad;
    const xAt = (i) => visTrim.length === 1 ? (pl + W - pr) / 2 : pl + (i / (visTrim.length - 1)) * (W - pl - pr);
    const yAt = (v) => pt + (1 - (v - ymin) / (ymax - ymin)) * (H - pt - pb);
    const dec = Math.max(...flat.map(Math.abs)) > 2 ? 1 : 4;

    let svg = "";
    for (let g = 0; g <= 4; g++) {
      const val = ymin + (g / 4) * (ymax - ymin), y = yAt(val);
      svg += `<line x1="${pl}" y1="${y}" x2="${W - pr}" y2="${y}" stroke="var(--border)" stroke-dasharray="2,3"/>` +
             `<text x="${pl - 8}" y="${y + 3.5}" text-anchor="end" fill="var(--muted)" font-size="11">${val.toFixed(dec)}</text>`;
    }
    const mIdx = visTrim.findIndex((r) => r.release_tag === "v2.6");
    if (mIdx > 0) {
      const xm = xAt(mIdx);
      svg += `<line x1="${xm}" y1="${pt}" x2="${xm}" y2="${H - pb}" stroke="var(--accent)" stroke-width="1.3" stroke-dasharray="4,3" opacity="0.8"/>` +
             `<text x="${xm + 5}" y="${pt + 11}" text-anchor="start" fill="var(--accent)" font-size="10.5" font-weight="600">4L / Adaptive introduced</text>`;
    }
    svg += visTrim.map((r, i) => `<text x="${xAt(i)}" y="${H - 10}" text-anchor="middle" fill="var(--muted)" font-size="11.5" font-weight="600">${r.release_tag}</text>`).join("");
    for (const s of series) {
      const pts = s.vals.map((v, i) => (v != null ? [xAt(i), yAt(v), v, visTrim[i].release_tag] : null)).filter(Boolean);
      if (pts.length > 1) svg += `<path d="${pts.map((p, k) => `${k ? "L" : "M"}${p[0].toFixed(1)},${p[1].toFixed(1)}`).join(" ")}" fill="none" stroke="${s.color}" stroke-width="2.2"/>`;
      for (const p of pts) svg += `<circle cx="${p[0].toFixed(1)}" cy="${p[1].toFixed(1)}" r="4.2" fill="${s.color}" stroke="var(--surface)" stroke-width="1.5"><title>${s.name} · ${p[3]}: ${p[2].toFixed(dec)}</title></circle>`;
    }
    box.innerHTML = `<svg viewBox="0 0 ${W} ${H}" width="100%" height="${H}">${svg}</svg>`;
    document.getElementById("tr-legend").innerHTML = series.map((s) => `<span class="legend-item"><span class="swatch" style="background:${s.color}"></span>${s.name}</span>`).join("");

    document.getElementById("tr-thead").innerHTML = `<tr><th>Series</th>${visTrim.map((r) => `<th class="num">${r.release_tag}</th>`).join("")}</tr>`;
    document.getElementById("tr-tbody").innerHTML = series.map((s) =>
      `<tr><th>${s.name}</th>${s.vals.map((v, i) => `<td class="num" data-label="${visTrim[i].release_tag}">${fmt(v, dec)}</td>`).join("")}</tr>`
    ).join("");
  }

  // --- VIEW 4: ADAPTIVE & BODE ---
  function renderAdaptive() {
    const curr = getCurr(), base = getBase();
    const cohorts = curr.clinical_eval?.cohorts || {};
    const rows = [
      ["PTB-XL F10", cohorts.ptbxl_f10, "#0969da"],
      ["MIMIC F9", cohorts.mimic_f9, "#1a7f37"],
      ["Georgia STE", cohorts.georgia_10k, "#9a6700"],
      ["Chapman 45k", cohorts.chapman_45k, "#8250df"],
    ].filter((x) => x[1] && x[1].auroc_3l != null && x[1].auroc_adaptive != null && x[1].auroc_4l != null);
    const pBox = document.getElementById("ad-pareto");
    if (rows.length) {
      const W = 500, H = 205, pl = 48, pr = 88, pt = 14, pb = 28;
      const allY = rows.flatMap(([, c]) => [c.auroc_3l, c.auroc_adaptive, c.auroc_4l]);
      const ymin = Math.min(...allY) - 0.008, ymax = Math.max(...allY) + 0.008;
      const xAt = (s) => pl + ((s - 2.95) / 1.1) * (W - pl - pr);
      const yAt = (v) => pt + (1 - (v - ymin) / (ymax - ymin)) * (H - pt - pb);
      let svg = "";
      for (const s of [3.0, 3.5, 4.0]) svg += `<line x1="${xAt(s)}" y1="${pt}" x2="${xAt(s)}" y2="${H - pb}" stroke="var(--border)" stroke-dasharray="2,3"/><text x="${xAt(s)}" y="${H - 10}" text-anchor="middle" fill="var(--muted)" font-size="10.5">${s.toFixed(1)}L</text>`;
      for (let g = 0; g <= 3; g++) { const v = ymin + (g / 3) * (ymax - ymin); svg += `<text x="${pl - 6}" y="${yAt(v) + 3.5}" text-anchor="end" fill="var(--muted)" font-size="10">${v.toFixed(3)}</text>`; }
      for (const [name, c, col] of rows) {
        const p3 = [xAt(3.0), yAt(c.auroc_3l)], pa = [xAt(c.avg_scans || 3.5), yAt(c.auroc_adaptive)], p4 = [xAt(4.0), yAt(c.auroc_4l)];
        svg += `<path d="M${p3[0]},${p3[1]} L${pa[0]},${pa[1]} L${p4[0]},${p4[1]}" fill="none" stroke="${col}" stroke-width="2"/>`;
        svg += `<circle cx="${p3[0]}" cy="${p3[1]}" r="3" fill="${col}"/><circle cx="${pa[0]}" cy="${pa[1]}" r="5" fill="${col}" stroke="var(--surface)" stroke-width="1.5"><title>${name} Adaptive (${(c.avg_scans||3.5).toFixed(2)}L): ${c.auroc_adaptive.toFixed(4)}</title></circle><circle cx="${p4[0]}" cy="${p4[1]}" r="3" fill="${col}"/>`;
        svg += `<text x="${p4[0] + 6}" y="${p4[1] + 3.5}" fill="${col}" font-size="10" font-weight="600">${name}</text>`;
      }
      pBox.innerHTML = `<svg viewBox="0 0 ${W} ${H}" width="100%" height="${H}">${svg}</svg>`;
    }

    const sBox = document.getElementById("ad-slabs");
    const withSlabs = releases.filter((r) => r.clinical_eval?.slab_energy && Object.keys(r.clinical_eval.slab_energy).length);
    const sKeys = [
      ["Slab_A_Trunk_256", "Slab A Trunk", "#6e7781"],
      ["Slab_B_Recip_192", "Slab B Recip", "#d29922"],
      ["Slab_C_BeatCNN_192", "Slab C BeatCNN", "#0969da"],
      ["Slab_D_PhysVCG_128", "Slab D Phys+VCG", "#1a7f37"],
    ];
    if (withSlabs.length) {
      const W = 500, H = 185, pl = 38, pr = 14, pt = 10, pb = 26;
      const bw = Math.min(64, (W - pl - pr) / withSlabs.length - 18);
      let svg = "";
      withSlabs.forEach((r, i) => {
        const cx = pl + ((i + 0.5) / withSlabs.length) * (W - pl - pr);
        let yCur = H - pb;
        for (const [sk, lbl, col] of sKeys) {
          const pct = Number(r.clinical_eval.slab_energy?.[sk]?.h0_proj_pct || 0);
          const bh = (pct / 100) * (H - pt - pb);
          yCur -= bh;
          svg += `<rect x="${(cx - bw / 2).toFixed(1)}" y="${yCur.toFixed(1)}" width="${bw.toFixed(1)}" height="${bh.toFixed(1)}" fill="${col}"><title>${r.release_tag} · ${lbl}: ${pct.toFixed(1)}%</title></rect>`;
        }
        svg += `<text x="${cx.toFixed(1)}" y="${H - 8}" text-anchor="middle" fill="var(--muted)" font-size="11" font-weight="600">${r.release_tag}</text>`;
      });
      const leg = sKeys.map(([, lbl, col]) => `<span class="legend-item"><span class="swatch" style="background:${col}"></span>${lbl}</span>`).join("");
      sBox.innerHTML = `<svg viewBox="0 0 ${W} ${H}" width="100%" height="${H}">${svg}</svg><div class="legend">${leg}</div>`;
    }

    const bode = curr.clinical_eval?.watch_bode || {}, bBase = base?.clinical_eval?.watch_bode || {};
    document.getElementById("ad-bode-tbody").innerHTML = Object.keys(bode).map((k) => {
      const c = bode[k], b = bBase[k] || {};
      return `<tr><th>${c.label || k}</th><td class="num" data-label="4L">${cellVal(c.auroc_4l, b.auroc_4l, 4)}</td><td class="num" data-label="Adaptive">${cellVal(c.auroc_adaptive, b.auroc_adaptive, 4)}</td><td class="num" data-label="Cov">${fmt(c.cov_4l_pct, 1, "%")}</td></tr>`;
    }).join("");

    const lad = curr.clinical_eval?.motion_ladder || {}, lBase = base?.clinical_eval?.motion_ladder || {};
    document.getElementById("ad-ladder-tbody").innerHTML = Object.keys(lad).map((k) => {
      const c = lad[k], b = lBase[k] || {};
      return `<tr><th><code>${k}</code></th><td class="num" data-label="4L">${cellVal(c.auroc_4l, b.auroc_4l, 4)}</td><td class="num" data-label="Cov">${cellVal(c.cov_pct, b.cov_pct, 1, "%")}</td><td class="num" data-label="RI Sens">${cellVal(c.ri_sens_pct, b.ri_sens_pct, 1, "%")}</td></tr>`;
    }).join("");
  }

  // --- VIEW 5: MODEL DIFF ---
  const dfFilter = document.getElementById("df-filter");
  function renderDiff() {
    const a = getBase() || releases[0], b = getCurr();
    document.getElementById("df-title").textContent = `Model Diff: ${a.release_tag} → ${b.release_tag}`;
    document.getElementById("df-col-a").textContent = a.release_tag;
    document.getElementById("df-col-b").textContent = b.release_tag;
    const rows = [];
    for (const ck of ["ptbxl_f10", "mimic_f9", "georgia_10k", "georgia_10k_terr_isch", "chapman_45k"]) {
      const ca = a.clinical_eval?.cohorts?.[ck] || {}, cb = b.clinical_eval?.cohorts?.[ck] || {};
      rows.push([COHORT_LABELS[ck], "Adaptive (3→4L) AUROC", ca.auroc_adaptive, cb.auroc_adaptive, 4, "", true]);
      rows.push([COHORT_LABELS[ck], "4L AUROC", ca.auroc_4l, cb.auroc_4l, 4, "", true]);
      rows.push([COHORT_LABELS[ck], "3L AUROC", ca.auroc_3l, cb.auroc_3l, 4, "", true]);
      rows.push([COHORT_LABELS[ck], "Pure-Normal Clear T-", ca.norm_t_minus_pct, cb.norm_t_minus_pct, 1, "%", true]);
      if (ca.ber_auroc != null || cb.ber_auroc != null) rows.push([COHORT_LABELS[ck], "BER Stage-2 AUROC", ca.ber_auroc, cb.ber_auroc, 4, "", true]);
    }
    for (const bk of Object.keys(b.clinical_eval?.watch_bode || {})) {
      const ba = a.clinical_eval?.watch_bode?.[bk] || {}, bb = b.clinical_eval?.watch_bode?.[bk] || {};
      rows.push([bb.label || bk, "4L Bode AUROC", ba.auroc_4l, bb.auroc_4l, 4, "", true]);
    }
    const mode = dfFilter.value;
    const filtered = rows.filter(([, , va, vb, d, , hib]) => {
      if (mode === "all") return true;
      if (va == null || vb == null) return false;
      const diff = vb - va;
      if (mode === "changed") return Math.abs(diff) >= Math.pow(10, -d);
      return ((diff > 0) !== hib) && Math.abs(diff) >= Math.pow(10, -d);
    });
    document.getElementById("df-tbody").innerHTML = filtered.map(([c, m, va, vb, d, suf, hib]) => {
      const diff = (va != null && vb != null) ? vb - va : null;
      const cls = diff == null ? "neu" : (((diff >= 0) === hib) ? "pos" : "neg");
      return `<tr><th>${c}</th><td data-label="Metric">${m}</td><td class="num" data-label="${a.release_tag}">${fmt(va, d, suf)}</td><td class="num" data-label="${b.release_tag}">${fmt(vb, d, suf)}</td><td class="num ${cls}" data-label="Delta">${diff == null ? "—" : (diff > 0 ? "+" : "") + fmt(diff, d, suf)}</td></tr>`;
    }).join("");
  }

  // --- VIEW 6: MODEL VERSIONS ---
  function renderReleases() {
    document.getElementById("rel-tbody").innerHTML = [...releases].reverse().map((r) => {
      const st = (r.safety_gates?.overall || "WARN").toLowerCase();
      return `<tr>
        <th>${r.release_tag}${r.is_current ? " (current)" : ""}</th>
        <td data-label="Date">${r.date || "—"}</td>
        <td data-label="Version"><code>${r.model_version || "—"}</code></td>
        <td data-label="SHA-256"><code>${(r.checkpoint_sha256 || "—").slice(0, 16)}</code></td>
        <td data-label="Gates"><span class="gate-inline ${st}">${st.toUpperCase()}</span></td>
        <td data-label="Benchmarks">${r.benchmarks_present.length} JSONs</td>
      </tr>`;
    }).join("");
  }

  function renderAll() {
    renderOverview();
    renderVirtualTrial();
    renderScenarios();
    renderTrends();
    renderAdaptive();
    renderDiff();
  }

  selCurr.addEventListener("change", () => { writeHashState(activeView, true); renderAll(); });
  selBase.addEventListener("change", () => { writeHashState(activeView, true); renderAll(); });
  document.getElementById("ov-vt-noise").addEventListener("change", renderOverview);
  document.getElementById("ov-vt-arm").addEventListener("change", renderOverview);
  vtArm.addEventListener("change", renderVirtualTrial);
  trSrc.addEventListener("change", () => { syncTrendControls(); renderTrends(); });
  for (const el of [trCoh, trNoise, trArm, trMet, trY, trWin]) el.addEventListener("change", renderTrends);
  dfFilter.addEventListener("change", renderDiff);

  applyHashFromUrl();
  writeHashState(activeView, true);
  syncTrendControls();
  renderReleases();
  renderAll();
})();
"""


def build_evidence_site(
    root: Path,
    out_dir: Path,
    *,
    repo_slug: str = DEFAULT_REPO_SLUG,
) -> dict[str, Any]:
    """Build deterministic static Evidence Observatory files under `out_dir`."""
    ledger = build_evidence_ledger(root, repo_slug=repo_slug)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "data").mkdir(parents=True, exist_ok=True)
    (out_dir / "assets").mkdir(parents=True, exist_ok=True)

    (out_dir / "data" / "evidence.json").write_text(
        json.dumps(ledger, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    (out_dir / "index.html").write_text(_INDEX_HTML, encoding="utf-8")
    (out_dir / "assets" / "styles.css").write_text(_STYLES_CSS, encoding="utf-8")
    (out_dir / "assets" / "app.js").write_text(_APP_JS, encoding="utf-8")
    return {
        "out_dir": str(out_dir),
        "n_releases": len(ledger["releases"]),
        "release_tags": [r["release_tag"] for r in ledger["releases"]],
        "latest_gate_status": ledger["releases"][-1]["safety_gates"]["overall"] if ledger["releases"] else "NONE",
    }
