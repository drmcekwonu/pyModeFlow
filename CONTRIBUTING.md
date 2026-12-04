# Contributing

Thank you for helping to improve `pyModeFlow`! Bug reports, questions, documentation fixes and new
features are all welcome.

## Development setup

```bash
git clone https://github.com/drmcekwonu/pyModeFlow.git
cd modeflow
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -e ".[dev,mat73]"
pytest                    # about 15 s
ruff check .              # style and imports
```

## Workflow

1. Open an issue first for larger changes.
2. Branch from `main`: `git switch -c feature/short-name`.
3. Add or update tests. Numerical code should be checked against an independent reference
   (SciPy, an explicit formula, or the synthetic data of `modeflow.synthetic`, whose answer is known).
4. Add a line to the `[Unreleased]` section of `CHANGELOG.md`.
5. Open a pull request. CI runs the tests on Linux, macOS and Windows for Python 3.9-3.13.

## Conventions

- One data convention: velocity components are `[N, Nt]` with `N = nx*ny`; document any new option
  that touches it.
- Command line tools and Python classes must stay in step: every option has a class argument.
- User-facing errors are `ValueError` / `FileNotFoundError` with a clear message; the CLI turns
  them into `error: ...` and creates no output folder on failure.
- Commit messages: short imperative summary, for example `Add Hann window option to spod`.

## Releases

Maintainers: see [docs/releasing.md](docs/releasing.md). Versions follow Semantic Versioning and
come from git tags, so there is no version number to edit in the code.
