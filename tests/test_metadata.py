"""Project metadata that the release process depends on."""

import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def _read(name):
    p = ROOT / name
    if not p.exists():  # e.g. when the tests are run from an installed package
        pytest.skip(f"{name} not available")
    return p.read_text(encoding="utf-8")


def test_citation_file_has_required_fields():
    text = _read("CITATION.cff")
    for key in ("cff-version:", "title:", "authors:", "version:", "date-released:", "license:", "references:"):
        assert key in text, key
    # the methods the package implements must be cited
    assert "10.2514/1.J058809" in text          # Schmidt & Colonius 2020 (SPOD)
    assert "10.1109/TAU.1967.1161901" in text   # Welch 1967


def test_changelog_has_unreleased_section_and_current_format():
    text = _read("CHANGELOG.md")
    assert "## [Unreleased]" in text
    assert re.search(r"^## \[\d+\.\d+\.\d+\] - \d{4}-\d{2}-\d{2}$", text, re.M)


def test_release_workflow_triggers_on_version_tags():
    text = _read(".github/workflows/release.yml")
    assert 'tags: ["v*"]' in text and "gh-action-pypi-publish" in text
