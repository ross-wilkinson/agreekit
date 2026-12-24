# Contributing to agreekit

Contributions, bug reports, and documentation improvements are welcome.

## Development Setup

```bash
git clone https://github.com/ross-wilkinson/agreekit.git
cd agreekit
pip install -e ".[dev]"
```

## Running Tests and Linting

Run the core test suite and linter before opening a pull request:

```bash
pytest
ruff check src tests
```

To run optional dependency test suites, install the corresponding extras first:

```bash
pip install -e ".[bayes]"
pytest tests/test_bayes.py

pip install -e ".[viz]"
pytest tests/test_plots.py
```

## Issues and Pull Requests

- **Issues:** Open an issue on [GitHub](https://github.com/ross-wilkinson/agreekit/issues) with a minimal reproducible example, expected behavior, and installed package versions.
- **Pull requests:** Keep changes focused on a single fix or feature, add unit tests covering new behavior or edge cases, and confirm `pytest` and `ruff check src tests` pass cleanly.
