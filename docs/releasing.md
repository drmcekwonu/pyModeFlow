# Releasing

The version number is **not written in the code**: `setuptools-scm` reads it from the latest git tag
(`v0.2.0` -> `0.2.0`; commits after a tag get a `.devN` suffix). To release, update the changelog, tag, push.

## One-time setup

1. **GitHub repository.** Replace the placeholder user name everywhere, then push:

```bash
   grep -rl GITHUB-USERNAME . | xargs sed -i 's/GITHUB-USERNAME/<GITHUB-USERNAME>/g'
   git init -b main && git add . && git commit -m "Initial commit"
   git remote add origin git@github.com:<GITHUB-USERNAME>/pyModeFlow.git
   git push -u origin main
   git tag v0.1.0 && git push origin v0.1.0        # first release (see below)
```

2. **PyPI name.** Check that `pyModeFlow` is still free at <https://pypi.org/project/pymodeflow/> (otherwise change
   `name` in `pyproject.toml` and the folder `src/modeflow`).
3. **PyPI trusted publishing** (no tokens): on <https://pypi.org/manage/account/publishing/> add a *pending publisher*:
   project `pyModeflow`, owner `<mcekwonu>`, repository `pyModeFlow`, workflow `release.yml`, environment `pypi`.
   Do the same on <https://test.pypi.org> with environment `testpypi`. In the GitHub repository create the
   environments `pypi` and `testpypi` (Settings -> Environments).
4. **Zenodo DOI.** Log in to <https://zenodo.org> with GitHub, switch on the repository under *GitHub*. Every GitHub
   release is then archived and gets a DOI. Put the concept DOI in `CITATION.cff` (`doi:`) and in the README badge.
5. *(optional)* **Docs site.** `pip install -e ".[docs]" && mkdocs gh-deploy`.

## Every release

1. Make sure `main` is green (CI) and merge what should be in.
2. Edit `CHANGELOG.md`: move *Unreleased* entries under `## [X.Y.Z] - date`.
3. Edit `CITATION.cff`: `version:` and `date-released:`.
4. Commit: `git commit -am "Release X.Y.Z"`.
5. Tag and push:

```bash
   git tag -a vX.Y.Z -m "pyModeFlow X.Y.Z"
   git push origin main --tags
```
6. The `Release` workflow runs the tests, builds the sdist and wheel, uploads them to PyPI, and creates a GitHub
   release with generated notes. Zenodo archives the release.
7. Check: `pip install -U pymodeflow && python -c "import pymodeflow; print(pymodeflow.__version__)"`.

**Pre-releases.** Tags such as `v0.2.0rc1` go to TestPyPI and to a GitHub *pre-release*, not to PyPI:
`pip install -i https://test.pypi.org/pymodeflow/ --extra-index-url https://pypi.org/pymodeflow==0.2.0rc1`.

## Versioning rules (Semantic Versioning)

| change | bump | example |
| --- | --- | --- |
| bug fix, no interface change | patch | 0.1.0 -> 0.1.1 |
| new option / tool, backwards compatible | minor | 0.1.1 -> 0.2.0 |
| renamed/removed option, changed default or output layout | major (minor while `0.x`) | 0.2.0 -> 1.0.0 |

Never re-upload a version that has been published; fix forward with a new patch release.

## Local build check

```bash
pip install build twine
python -m build && twine check --strict dist/*
```
