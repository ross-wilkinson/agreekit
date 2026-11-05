"""Automated CI verification test executing all Phase 2 runbooks programmatically.

Guarantees all 6 runbooks in agreekit/notebooks execute without drift or failure,
satisfying ADR-014.
"""

from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

import nbformat as nbf
import plotly.graph_objects as go
import pytest

NOTEBOOKS_DIR = Path(__file__).resolve().parent.parent / "notebooks"

EXPECTED_NOTEBOOKS = [
    "01_paired_firmware_non_inferiority.ipynb",
    "02_repeated_measures_variance_decomposition.ipynb",
    "03_dual_wrist_cliffs_delta_dominance.ipynb",
    "04_cadence_lock_harmonic_investigation.ipynb",
    "05_predecessor_transitive_bridge.ipynb",
    "06_two_gate_launch_readiness_scorecard.ipynb",
]


def test_all_runbooks_exist():
    """Verifies all 6 Phase 2 runbooks exist in notebooks/."""
    assert NOTEBOOKS_DIR.is_dir(), f"Notebooks dir not found at {NOTEBOOKS_DIR}"
    existing = [p.name for p in NOTEBOOKS_DIR.glob("*.ipynb")]
    for expected in EXPECTED_NOTEBOOKS:
        assert expected in existing, f"Missing expected runbook: {expected}"


@pytest.mark.parametrize("filename", EXPECTED_NOTEBOOKS)
def test_runbook_structural_standards(filename: str):
    """Verifies ADR-014 structural standards: metadata, markdown headers, and dual Plotly (px + go)."""
    path = NOTEBOOKS_DIR / filename
    assert path.exists()

    nb = nbf.read(path, as_version=4)
    assert nb.nbformat == 4
    assert len(nb.cells) > 5

    cell_types = [c.cell_type for c in nb.cells]
    assert "markdown" in cell_types
    assert "code" in cell_types

    # ADR-014 content and architectural requirements
    full_text = " ".join(c.source for c in nb.cells)
    assert "Executive Summary" in full_text
    assert "Formal Methods Paragraph" in full_text
    assert "summary_df" in full_text or "Executive Summary Table" in full_text
    assert "write_html" in full_text
    assert "px." in full_text, f"{filename} does not use plotly.express (px)"
    assert "go." in full_text, f"{filename} does not use plotly.graph_objects (go)"


@pytest.mark.parametrize("filename", EXPECTED_NOTEBOOKS)
def test_runbook_programmatic_execution(filename: str):
    """Executes all code cells in the notebook sequentially, guaranteeing zero errors or drift."""
    path = NOTEBOOKS_DIR / filename
    nb = nbf.read(path, as_version=4)

    # Monkeypatch Figure.show to headless no-op for CI execution
    original_show = go.Figure.show
    go.Figure.show = lambda *args, **kwargs: None

    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    # Execute inside a temporary directory to isolate HTML exports
    orig_cwd = os.getcwd()
    with tempfile.TemporaryDirectory() as tmpdir:
        os.chdir(tmpdir)
        try:
            namespace = {
                "display": lambda *args, **kwargs: None,
                "__name__": "__main__",
            }

            for idx, cell in enumerate(nb.cells):
                if cell.cell_type == "code":
                    code = cell.source
                    try:
                        exec(code, namespace)  # noqa: S102
                    except Exception as err:  # noqa: BLE001
                        pytest.fail(
                            f"Execution failed in {filename} cell {idx}:\n"
                            f"--- Code ---\n{code}\n"
                            f"--- Error ---\n{err}"
                        )

            # Specific assertions on the produced artifacts per runbook
            if filename == "01_paired_firmware_non_inferiority.ipynb":
                assert "ba_result" in namespace
                assert "tost_result" in namespace
                assert "assurance" in namespace
                assert namespace["tost_result"].equivalent is True
                assert namespace["assurance"] >= 0.90
            elif filename == "02_repeated_measures_variance_decomposition.ipynb":
                assert "vc" in namespace
                assert "vif" in namespace
                assert "understatement_pct" in namespace
                assert namespace["understatement_pct"] > 50.0  # Demonstrates pseudoreplication trap
                assert namespace["vc"].icc > 0.50
                assert namespace["vif"] > 1.0
            elif filename == "03_dual_wrist_cliffs_delta_dominance.ipynb":
                assert "res" in namespace
                assert namespace["res"].dominance in ("small", "medium", "large")
                assert namespace["res"].delta > 0.0
            elif filename == "04_cadence_lock_harmonic_investigation.ipynb":
                assert "v1_hci" in namespace
                assert "v2_hci" in namespace
                assert "cadence_lock_index" in namespace
                assert "harmonic_contamination_duration_s" in namespace
                assert "Sxx" in namespace  # Verifies STFT spectrogram computed
                assert "fig_spec" in namespace  # Verifies interactive Plotly spectrogram
                assert namespace["v1_hci"] > 10.0  # Legacy suffers cadence lock
                assert namespace["v2_hci"] == 0.0  # Hardened firmware immune
                assert namespace["cadence_lock_index"] > 10.0
            elif filename == "05_predecessor_transitive_bridge.ipynb":
                assert "delta_31" in namespace
                assert "se_31" in namespace
                assert "is_ni_31" in namespace
                assert not namespace["is_ni_31"]  # Catches silent quality drift!
                assert "vc_21" in namespace
                assert "vc_32" in namespace
            elif filename == "06_two_gate_launch_readiness_scorecard.ipynb":
                assert "sc_alpha" in namespace
                assert "sc_beta" in namespace
                assert "sc_gamma" in namespace
                assert "sc_delta" in namespace
                assert namespace["sc_alpha"].quadrant.value == "GREEN_GO"
                assert namespace["sc_beta"].quadrant.value == "AMBER_PARITY_RISK"
                assert namespace["sc_gamma"].quadrant.value == "AMBER_QUALITY_DEBT"
                assert namespace["sc_delta"].quadrant.value == "RED_NOGO"

        finally:
            os.chdir(orig_cwd)
            go.Figure.show = original_show
