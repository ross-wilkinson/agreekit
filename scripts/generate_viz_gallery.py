"""Build the agreekit interactive Plotly visualization gallery and PNG previews.

Uses real published / public datasets already stored in the repository:
  1. Bland & Altman (2007), Table 1 (60 pairs, 12 subjects) + saved Bayesian
     hierarchical Normal 94% HDI summary from ``reports/ba2007-bayesian-workflow/``.
  2. PhysioNet BIDMC v1.0.0 PPG vs. ECG ``sub15`` (1,740 rows, 53 subjects) from
     ``data/public/bidmc/bidmc_*_Numerics.csv``.
  3. Aggressor rare-event Clopper-Pearson upper-bound showcase (synthetic scenario
     matching realistic wearable gating evaluation).

Run:
    C:\\repos\\agreekit\\.venv\\Scripts\\python.exe scripts/generate_viz_gallery.py
"""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import agreekit as ak
import agreekit.plots as ak_plots

BA2007_FIXTURE = REPO_ROOT / "reports" / "ba2007-bayesian-workflow" / "ba2007_owv_fixture.json"
BIDMC_DIR = REPO_ROOT / "data" / "public" / "bidmc"
GALLERY_PATH = REPO_ROOT / "reports" / "viz-gallery" / "agreekit_viz_gallery.html"
DOCS_ASSETS_DIR = REPO_ROOT / "docs" / "assets"
PREVIEW_DIR = Path(
    r"C:\Users\wilki\.gemini\antigravity\brain\61f52093-90fe-45a2-9a63-30a61e51d081\scratch\viz_preview"
)
PUPPETEER_PATH = Path(r"C:\repos\f1-track-predictor\web\node_modules\puppeteer-core")
CHROME_CANDIDATES = (
    Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe"),
    Path(r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe"),
    Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"),
)


def _load_ba2007() -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    raw = json.loads(BA2007_FIXTURE.read_text(encoding="utf-8"))
    ds = raw["dataset"]
    diff = np.asarray(ds["diffs"], dtype=float)
    mean = np.asarray(ds["means"], dtype=float)
    subject = np.asarray(ds["subjects"], dtype=int) + 1  # 1-indexed for readable hover
    bayes_normal = raw["bayesian"]["normal"]["summary"]
    return diff, mean, subject, bayes_normal


def _load_bidmc_sub15() -> pd.DataFrame:
    files = sorted(BIDMC_DIR.glob("bidmc_*_Numerics.csv"))
    if len(files) != 53:
        raise RuntimeError(f"Expected 53 BIDMC CSVs in {BIDMC_DIR}, found {len(files)}")
    frames: list[pd.DataFrame] = []
    for path in files:
        sid = int(path.name.split("_")[1])
        df = pd.read_csv(path)
        df.columns = [c.strip() for c in df.columns]
        df["subject"] = sid
        frames.append(df)
    raw = pd.concat(frames, ignore_index=True)
    for col in ("Time [s]", "HR", "PULSE"):
        raw[col] = pd.to_numeric(raw[col], errors="coerce")
    valid = raw.dropna(subset=["Time [s]", "HR", "PULSE"]).copy()
    valid["diff"] = valid["PULSE"] - valid["HR"]
    valid["mean_hr"] = 0.5 * (valid["PULSE"] + valid["HR"])
    sub15 = valid[valid["Time [s]"] % 15 == 0].copy().reset_index(drop=True)
    return sub15


def _find_chrome() -> Path:
    for cand in CHROME_CANDIDATES:
        if cand.exists():
            return cand
    raise RuntimeError("No Chromium/Chrome/Edge executable found for PNG rendering")


def _render_pngs_with_puppeteer(figures: dict[str, object], out_dir: Path) -> list[Path]:
    """Render each Plotly figure to a crisp 1440-wide @2x PNG via puppeteer-core."""
    import plotly.io as pio

    out_dir.mkdir(parents=True, exist_ok=True)
    chrome_exe = _find_chrome()
    if not PUPPETEER_PATH.exists():
        raise RuntimeError(f"puppeteer-core not found at {PUPPETEER_PATH}")

    # Extract bundled Plotly.js once to a temp file so offline rendering is instant
    with tempfile.TemporaryDirectory(prefix="agreekit_viz_") as tmp:
        tmp_dir = Path(tmp)
        html_jobs: list[dict[str, str]] = []
        for stem, fig in figures.items():
            bg = str(getattr(fig.layout, "paper_bgcolor", "#0D1117"))
            frag = pio.to_html(
                fig,
                include_plotlyjs=True,
                full_html=False,
                div_id="plot",
                config={"displayModeBar": False, "responsive": False},
            )
            # Fix crisp desktop render width matching 1440x900 aesthetic
            page_html = f"""<!doctype html>
<html>
<head>
  <meta charset="utf-8">
  <style>
    * {{ box-sizing: border-box; }}
    html, body {{
      margin: 0;
      padding: 24px 32px;
      background: {bg};
      width: 1440px;
      overflow: hidden;
    }}
    #frame {{
      width: 1376px;
      margin: 0 auto;
    }}
  </style>
</head>
<body>
  <div id="frame">{frag}</div>
</body>
</html>
"""
            html_file = tmp_dir / f"{stem}.html"
            html_file.write_text(page_html, encoding="utf-8")
            png_file = out_dir / f"{stem}.png"
            html_jobs.append(
                {
                    "html": str(html_file.resolve().as_uri()),
                    "png": str(png_file.resolve()),
                    "bg": bg,
                }
            )

        jobs_json = tmp_dir / "jobs.json"
        jobs_json.write_text(json.dumps(html_jobs, indent=2), encoding="utf-8")

        node_script = tmp_dir / "render.mjs"
        puppeteer_uri = (PUPPETEER_PATH / "lib" / "esm" / "puppeteer" / "puppeteer-core.js").as_uri()
        node_script.write_text(
            f"""
import fs from 'node:fs';
import puppeteer from {json.dumps(puppeteer_uri)};

const jobs = JSON.parse(fs.readFileSync({json.dumps(str(jobs_json))}, 'utf8'));
const browser = await puppeteer.launch({{
  executablePath: {json.dumps(str(chrome_exe))},
  headless: 'new',
  args: ['--no-sandbox', '--disable-setuid-sandbox', '--disable-gpu'],
}});

try {{
  const page = await browser.newPage();
  await page.setViewport({{ width: 1440, height: 900, deviceScaleFactor: 2 }});
  for (const job of jobs) {{
    await page.goto(job.html, {{ waitUntil: 'load', timeout: 30000 }});
    await page.waitForSelector('#plot .main-svg', {{ timeout: 15000 }});
    await page.evaluate(() => new Promise(r => requestAnimationFrame(() => requestAnimationFrame(r))));
    const frame = await page.$('#frame');
    const box = await frame.boundingBox();
    const clipHeight = Math.min(900, Math.max(420, Math.ceil(box.height + 48)));
    await page.setViewport({{ width: 1440, height: clipHeight, deviceScaleFactor: 2 }});
    await page.evaluate(() => new Promise(r => requestAnimationFrame(() => requestAnimationFrame(r))));
    await page.screenshot({{ path: job.png, fullPage: false }});
    console.log('RENDERED', job.png, '1440x' + clipHeight + '@2x');
  }}
}} finally {{
  await browser.close();
}}
""",
            encoding="utf-8",
        )

        # Prefer CommonJS require if ESM path varies
        if not (PUPPETEER_PATH / "lib" / "esm" / "puppeteer" / "puppeteer-core.js").exists():
            node_script = tmp_dir / "render.cjs"
            node_script.write_text(
                f"""
const fs = require('node:fs');
const puppeteer = require({json.dumps(str(PUPPETEER_PATH))});

(async () => {{
  const jobs = JSON.parse(fs.readFileSync({json.dumps(str(jobs_json))}, 'utf8'));
  const browser = await puppeteer.launch({{
    executablePath: {json.dumps(str(chrome_exe))},
    headless: 'new',
    args: ['--no-sandbox', '--disable-setuid-sandbox', '--disable-gpu'],
  }});
  try {{
    const page = await browser.newPage();
    await page.setViewport({{ width: 1440, height: 900, deviceScaleFactor: 2 }});
    for (const job of jobs) {{
      await page.goto(job.html, {{ waitUntil: 'load', timeout: 30000 }});
      await page.waitForSelector('#plot .main-svg', {{ timeout: 15000 }});
      await page.evaluate(() => new Promise(r => requestAnimationFrame(() => requestAnimationFrame(r))));
      const frame = await page.$('#frame');
      const box = await frame.boundingBox();
      const clipHeight = Math.min(900, Math.max(420, Math.ceil(box.height + 48)));
      await page.setViewport({{ width: 1440, height: clipHeight, deviceScaleFactor: 2 }});
      await page.evaluate(() => new Promise(r => requestAnimationFrame(() => requestAnimationFrame(r))));
      await page.screenshot({{ path: job.png, fullPage: false }});
      console.log('RENDERED', job.png, '1440x' + clipHeight + '@2x');
    }}
  }} finally {{
    await browser.close();
  }}
}})().catch(err => {{ console.error(err); process.exit(1); }});
""",
                encoding="utf-8",
            )

        proc = subprocess.run(["node", str(node_script)], capture_output=True, text=True, check=False)
        if proc.returncode != 0:
            raise RuntimeError(f"Puppeteer render failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}")
        print(proc.stdout.strip())

    return [out_dir / f"{stem}.png" for stem in figures]


def main() -> None:
    ba_diff, ba_mean, ba_subj, ba_bayes = _load_ba2007()
    ba_res = ak.bland_altman(ba_diff, ba_subj, k=1.96, confidence=0.95, n_boot=5000, seed=1760)
    ba_vc = ba_res.components

    bidmc = _load_bidmc_sub15()
    b_diff = bidmc["diff"].to_numpy(dtype=float)
    b_mean = bidmc["mean_hr"].to_numpy(dtype=float)
    b_hr = bidmc["HR"].to_numpy(dtype=float)
    b_pulse = bidmc["PULSE"].to_numpy(dtype=float)
    b_subj = bidmc["subject"].to_numpy(dtype=int)
    b_res = ak.bland_altman(b_diff, b_subj, k=1.96, confidence=0.95, n_boot=5000, seed=2671)

    # Sadler (2019) reference-axis variance function on BIDMC HR -> PULSE - HR
    sadler_bidmc = ak.sadler_bland_altman(
        b_hr,
        b_pulse,
        subject=b_subj,
        model="rocke_lorenzato",
        u_axis="reference",
    )

    # Realistic aggressor false-alarm example showing alert-red threshold breach on gated bound
    aggr_res = ak.aggressor_metrics(n_total=1200, n_false_alarms=2, n_gated=168, confidence=0.95)

    # Single-mode Bayesian LoAs (new clean default: compare_freq=False)
    fig_ba_dark = ak_plots.plot_bland_altman(
        ba_diff,
        ba_mean,
        ba_subj,
        ba=ba_res,
        title="Bland & Altman (2007) — Cardiac Ejection Fraction (RV − IC · Bayesian 94% HDI)",
        unit="",
        theme="dark",
        show_marginal=True,
        bayes_summary=ba_bayes,
    )
    fig_ba_light = ak_plots.plot_bland_altman(
        ba_diff,
        ba_mean,
        ba_subj,
        ba=ba_res,
        title="Bland & Altman (2007) — Cardiac Ejection Fraction (RV − IC · Bayesian 94% HDI)",
        unit="",
        theme="light",
        show_marginal=True,
        bayes_summary=ba_bayes,
    )
    # Bake-off overlay showcasing compare_freq=True
    fig_ba_compare_dark = ak_plots.plot_bland_altman(
        ba_diff,
        ba_mean,
        ba_subj,
        ba=ba_res,
        title="Bland & Altman (2007) — Freq vs. Bayes Bake-Off (RV − IC)",
        unit="",
        theme="dark",
        show_marginal=True,
        bayes_summary=ba_bayes,
        compare_freq=True,
    )
    fig_bidmc_dark = ak_plots.plot_bland_altman(
        b_diff,
        b_mean,
        b_subj,
        ba=b_res,
        title="PhysioNet BIDMC (sub15) — PPG Pulse vs. ECG Heart Rate",
        unit="bpm",
        theme="dark",
        show_marginal=True,
        show_contours="auto",
    )
    fig_vc_dark = ak_plots.plot_variance_components(
        ba_vc,
        title="Variance Decomposition — Bland & Altman (2007)",
        unit="",
        theme="dark",
        bayes_summary=ba_bayes,
    )
    fig_sadler_dark = ak_plots.plot_sadler_variance(
        sadler_bidmc,
        b_hr,
        b_diff,
        title="Sadler Variance Function — PhysioNet BIDMC (PULSE − HR)",
        x_label="Reference ECG HR",
        unit="bpm",
        theme="dark",
        n_bins=9,
    )
    fig_aggr_dark = ak_plots.plot_aggressor_bounds(
        aggr_res,
        target_rate=0.02,
        title="Aggressor Testing — Motion Artifact False-Alarm Bounds",
        theme="dark",
    )

    # Save self-contained interactive HTML gallery
    gallery_figs = {
        "Bland & Altman (2007) · Blueprint Obsidian (Bayes 94% HDI)": fig_ba_dark,
        "Bland & Altman (2007) · Editorial Paper Light (Bayes 94% HDI)": fig_ba_light,
        "Bland & Altman (2007) · Freq vs. Bayes 94% HDI Bake-Off": fig_ba_compare_dark,
        "PhysioNet BIDMC sub15 · P50/P95 Contours & Wider-Bound KDE": fig_bidmc_dark,
        "Variance Decomposition · ANOVA vs. Bayesian 94% HDI": fig_vc_dark,
        "Sadler Variance Function · BIDMC Heteroscedasticity Check": fig_sadler_dark,
        "Aggressor False-Alarm Bounds · Clopper–Pearson 95% Upper Limit": fig_aggr_dark,
    }
    ak_plots.save_gallery_html(
        gallery_figs,
        GALLERY_PATH,
        title="agreekit · Interactive Visualization Gallery",
        subtitle=(
            "Real Bland & Altman (2007) and PhysioNet BIDMC v1.0.0 data · "
            "Blueprint Obsidian & Editorial Paper themes"
        ),
        theme="dark",
        include_plotlyjs=True,
    )
    print(f"GALLERY {GALLERY_PATH} ({GALLERY_PATH.stat().st_size / 1e6:.2f} MB)")

    # Render crisp static PNG previews (1440px wide @2x)
    preview_figs = {
        "ba2007_dark": fig_ba_dark,
        "ba2007_light": fig_ba_light,
        "ba2007_compare_dark": fig_ba_compare_dark,
        "bidmc_dark": fig_bidmc_dark,
        "variance_components_dark": fig_vc_dark,
        "sadler_bidmc_dark": fig_sadler_dark,
        "aggressor_dark": fig_aggr_dark,
    }
    # Force explicit layout width=1376 for crisp non-overflowing screenshots
    for fig in preview_figs.values():
        fig.update_layout(width=1376)

    png_paths = _render_pngs_with_puppeteer(preview_figs, PREVIEW_DIR)
    for p in png_paths:
        print(f"PNG {p} ({p.stat().st_size / 1024:.1f} KB)")

    # Copy refreshed showcase PNGs into docs/assets/
    DOCS_ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    asset_map = {
        "ba2007_dark.png": "plot_ba2007_dark.png",
        "bidmc_dark.png": "plot_bidmc_dark.png",
        "variance_components_dark.png": "plot_variance_components_dark.png",
        "aggressor_dark.png": "plot_aggressor_dark.png",
    }
    for src_name, dst_name in asset_map.items():
        dst = DOCS_ASSETS_DIR / dst_name
        shutil.copy2(PREVIEW_DIR / src_name, dst)
        print(f"ASSET {dst} ({dst.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
