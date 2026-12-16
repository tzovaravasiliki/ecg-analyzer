# Contributing

Thanks for your interest! Bug reports, new metrics and loaders are welcome.

## Setup

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate    macOS/Linux: source .venv/bin/activate
pip install -e ".[dev,app,docs]"
pre-commit install
```

## Before opening a pull request

```bash
ruff check . && ruff format .   # lint + format
mypy                            # strict type checking
pytest --cov                    # tests, coverage must stay >= 90 %
mkdocs serve                    # preview the docs at http://127.0.0.1:8000
```

`pre-commit` runs the first two automatically on every commit.

## Guidelines

- New signal-processing methods need a reference (paper or standard) in the docstring.
- Every public function has type hints and a Google-style docstring.
- Add tests against known values or synthetic ground truth; property-based tests are encouraged.
- Add a line to `CHANGELOG.md` under *Unreleased*.

## Releasing

1. Bump `__version__` in `src/ecg_analyzer/__init__.py` and update `CHANGELOG.md`.
2. `git tag v0.X.Y && git push --tags` — the release workflow publishes to PyPI and GitHub.
