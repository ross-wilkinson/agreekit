"""Lightweight tests for optional agreekit.bayes module.

Core CI runs without PyMC/nutpie/ArviZ installed, so heavy MCMC checks are
guarded with pytest.importorskip.
"""

from __future__ import annotations

import builtins
import subprocess
import sys

import numpy as np
import pytest

import agreekit.bayes as ak_bayes


def test_importing_agreekit_bayes_does_not_import_pymc_or_arviz():
    code = (
        "import sys, agreekit.bayes; "
        "assert 'pymc' not in sys.modules, 'pymc was eagerly imported'; "
        "assert 'arviz' not in sys.modules, 'arviz was eagerly imported'; "
        "assert 'arviz_plots' not in sys.modules, 'arviz_plots was eagerly imported'; "
        "assert 'arviz_stats' not in sys.modules, 'arviz_stats was eagerly imported'; "
        "assert 'matplotlib' not in sys.modules, 'matplotlib was eagerly imported'; "
        "assert 'nutpie' not in sys.modules, 'nutpie was eagerly imported'"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr


def test_missing_optional_deps_raises_helpful_import_error(monkeypatch):
    real_import = builtins.__import__

    def fake_import(name, *args, **kwargs):
        if name in {"pymc", "arviz"}:
            raise ImportError(f"simulated missing {name}")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", fake_import)
    with pytest.raises(ImportError, match=r"agreekit\[bayes\]"):
        ak_bayes.fit_bayesian_bland_altman([0.1, 0.2, 0.3, 0.4], [0, 0, 1, 1])


def test_default_seed_is_descriptive_and_not_42():
    assert ak_bayes.DEFAULT_RANDOM_SEED == sum(map(ord, "agreekit-bayes-ba"))
    assert ak_bayes.DEFAULT_RANDOM_SEED != 42


def test_input_validation_errors():
    with pytest.raises(ValueError, match="family"):
        ak_bayes._validate_inputs([0.1, 0.2, 0.3, 0.4], [0, 0, 1, 1], family="poisson", k=1.96, prior_scale=None)
    with pytest.raises(ValueError, match="empty"):
        ak_bayes._validate_inputs([], [], family="normal", k=1.96, prior_scale=None)
    with pytest.raises(ValueError, match="missing"):
        ak_bayes._validate_inputs([0.1, np.nan, 0.3, 0.4], [0, 0, 1, 1], family="normal", k=1.96, prior_scale=None)
    with pytest.raises(ValueError, match="non-finite"):
        ak_bayes._validate_inputs([0.1, np.inf, 0.3, 0.4], [0, 0, 1, 1], family="normal", k=1.96, prior_scale=None)
    with pytest.raises(ValueError, match="same length"):
        ak_bayes._validate_inputs([0.1, 0.2, 0.3], [0, 0], family="normal", k=1.96, prior_scale=None)
    with pytest.raises(ValueError, match="two subjects"):
        ak_bayes._validate_inputs([0.1, 0.2, 0.3], [0, 0, 0], family="normal", k=1.96, prior_scale=None)
    with pytest.raises(ValueError, match="repeated observations"):
        ak_bayes._validate_inputs([0.1, 0.2, 0.3], [0, 1, 2], family="normal", k=1.96, prior_scale=None)
    with pytest.raises(ValueError, match="prior_scale"):
        ak_bayes._validate_inputs([0.1, 0.2, 0.3, 0.4], [0, 0, 1, 1], family="normal", k=1.96, prior_scale=-1.0)


def test_bayesian_bland_altman_mcmc_smoke():
    pytest.importorskip("pymc")
    pytest.importorskip("nutpie")
    pytest.importorskip("arviz")

    rng = np.random.default_rng(sum(map(ord, "agreekit-bayes-smoke")))
    subjects = np.repeat(np.arange(8), 4)
    u = rng.normal(0.0, 0.5, size=8)
    diffs = 0.4 + u[subjects] + rng.normal(0.0, 0.3, size=subjects.size)

    idata = ak_bayes.fit_bayesian_bland_altman(
        diffs,
        subjects,
        family="normal",
        k=1.96,
        draws=300,
        tune=300,
        compile_kwargs={"mode": "NUMBA"},
    )
    assert "prior_predictive" in idata
    assert "posterior_predictive" in idata
    assert "log_likelihood" in idata
    assert "log_prior" in idata

    summary = ak_bayes.summarize_bayesian_ba(idata, hdi_prob=0.94)
    assert summary.family == "normal"
    assert summary.n_obs == 32
    assert summary.n_subjects == 8
    assert summary.loa_lower.mean < summary.bias.mean < summary.loa_upper.mean
    assert summary.bias.hdi_low < summary.bias.mean < summary.bias.hdi_high
    payload = summary.to_dict()
    assert payload["sigma_total"]["hdi_prob"] == 0.94


def test_plot_diagnostics_smoke(tmp_path):
    pytest.importorskip("pymc")
    pytest.importorskip("nutpie")
    pytest.importorskip("arviz")
    pytest.importorskip("matplotlib")

    rng = np.random.default_rng(sum(map(ord, "agreekit-bayes-diag-smoke")))
    subjects = np.repeat(np.arange(8), 4)
    u = rng.normal(0.0, 0.5, size=8)
    diffs = 0.4 + u[subjects] + rng.normal(0.0, 0.3, size=subjects.size)

    idata = ak_bayes.fit_bayesian_bland_altman(
        diffs,
        subjects,
        family="normal",
        k=1.96,
        draws=250,
        tune=250,
        compile_kwargs={"mode": "NUMBA"},
    )

    written = ak_bayes.plot_diagnostics(idata, tmp_path / "light", theme="light", dpi=200)
    expected_keys = {"trace", "rank", "posterior_predictive", "loo_pit", "khat", "psense"}
    assert set(written.keys()) == expected_keys
    for key, path in written.items():
        assert path.exists(), f"Missing plot file for {key}: {path}"
        assert path.name == f"{key}.png"
        raw = path.read_bytes()
        assert len(raw) > 2048, f"Plot file too small for {key}: {len(raw)} bytes"
        assert raw[:8] == b"\x89PNG\r\n\x1a\n", f"Invalid PNG header for {key}"

    # Verify dark theme + prefix + graceful skip when optional groups are absent
    minimal_idata = idata.copy()
    for group in ("posterior_predictive", "log_likelihood", "log_prior"):
        if hasattr(minimal_idata, group):
            delattr(minimal_idata, group)
    minimal_written = ak_bayes.plot_diagnostics(
        minimal_idata, tmp_path / "dark_min", theme="dark", dpi=120, prefix="min_"
    )
    assert set(minimal_written.keys()) == {"trace", "rank"}
    for key, path in minimal_written.items():
        assert path.exists() and path.name == f"min_{key}.png"
        assert path.stat().st_size > 2048
