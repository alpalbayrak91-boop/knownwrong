import json
from datetime import date
from pathlib import Path

import pytest

from knownwrong import model, osv, scan


@pytest.fixture
def advisory(tmp_path):
    d = tmp_path / "db" / "scipy" / "KWR-2026-0001"
    d.mkdir(parents=True)
    d.joinpath("measured.json").write_text(json.dumps({
        "first_affected": "1.4.0", "last_affected": "1.5.4", "first_fixed": "1.6.0", "oldest_is_affected": True,
        "releases": {"1.4.0": {"verdict": "affected"}, "1.4.1": {"verdict": "noenv"}, "1.5.4": {"verdict": "affected"},
                     "1.6.0": {"verdict": "fixed"}, "1.7.0": {"verdict": "fixed"}}}))
    return model.Advisory(
        id="KWR-2026-0001", package="scipy", title="t" * 20, symbols=("scipy.stats.pearson3.cdf",), condition="c",
        consequence="e", kind="wrong probability",
        typical="some", issue="https://x", fixes=("https://y",), reported=date(2020, 1, 1),
        fixed=date(2020, 2, 1), path=d)


@pytest.mark.parametrize("version, affected", [
    ("1.4.0", True), ("1.4.1", True), ("1.5.4", True), ("1.6.0", False), ("1.6.3", False), ("9.0", False),
    ("1.3.9", None), ("1.5.9", None)])
def test_affects(advisory, version, affected):
    assert advisory.affects(version) is affected


@pytest.mark.parametrize("code, level", [
    ("from scipy.stats import pearson3\npearson3.cdf(0, -1)", "likely"),
    ("from scipy import stats as s\ns.pearson3.cdf(0, -1)", "likely"),
    ("import scipy.stats\nscipy.stats.pearson3.cdf(0, -1)", "likely"),
    ("from scipy.stats import norm\nnorm.cdf(0)", "installed"),
    ("from scipy import stats\nd = stats.pearson3\nd.cdf(0, -1)", "maybe"),
    ("import numpy\nx.cdf(0)", "installed"),
])
def test_levels(advisory, tmp_path, code, level):
    f = tmp_path / "a.py"
    f.write_text(code)
    findings, bad = scan.scan([advisory], {"scipy": "1.5.4"}, [f])
    assert [x.level for x in findings] == [level] and not bad


def test_fixed_version_is_silent(advisory, tmp_path):
    assert scan.scan([advisory], {"scipy": "1.6.0"}, [tmp_path]) == ([], [])


def test_keyword_condition(advisory, tmp_path):
    from dataclasses import replace
    a = replace(advisory, symbols=("pandas.merge",), keywords={"how": "left"})
    for call, hit in (("pd.merge(a, b, how='left')", True), ("pd.merge(a, b)", False), ("pd.merge(a, b, how=h)", True),
                      ("pd.merge(a, b, how='inner')", False)):
        packages, calls = scan.calls_in("import pandas as pd\n" + call, "x.py")
        assert (scan.match(a, packages, calls)[0] == "likely") is hit, call


def test_unusual_condition_is_not_an_alarm(advisory, tmp_path):
    from dataclasses import replace
    f = tmp_path / "a.py"
    f.write_text("from scipy.stats import pearson3\npearson3.cdf(0, 1)")
    findings, _ = scan.scan([replace(advisory, typical="rare")], {"scipy": "1.5.4"}, [f])
    assert findings[0].level == "called"


def test_notebook(advisory, tmp_path):
    nb = tmp_path / "n.ipynb"
    nb.write_text(json.dumps({"cells": [
        {"cell_type": "markdown", "source": ["# x"]},
        {"cell_type": "code", "source": ["%matplotlib inline\n", "from scipy.stats import pearson3\n",
                                         "pearson3.cdf(0, -1)"]}]}))
    findings, bad = scan.scan([advisory], {"scipy": "1.5.4"}, [tmp_path])
    assert findings[0].level == "likely" and findings[0].calls[0].file.endswith("#cell1") and not bad


@pytest.mark.parametrize("name, text", [
    ("uv.lock", '[[package]]\nname = "SciPy"\nversion = "1.5.4"\n'),
    ("pylock.toml", '[[packages]]\nname = "scipy"\nversion = "1.5.4"\n'),
    ("requirements.txt", "scipy==1.5.4 \\\n    --hash=sha256:abc\n"),
    ("Pipfile.lock", '{"default": {"scipy": {"version": "==1.5.4"}}}'),
    ("environment.yml", "dependencies:\n  - scipy=1.5.4=py39h1\n"),
    ("pixi.lock", "- conda: https://conda.anaconda.org/conda-forge/linux-64/scipy-1.5.4-py39h1234_0.conda\n"),
])
def test_lock_formats(tmp_path, name, text):
    (tmp_path / name).write_text(text)
    assert scan.find_versions(tmp_path) == ({"scipy": "1.5.4"}, name)


def test_osv_events(advisory):
    r = osv.to_osv(advisory, "https://site")
    assert r["affected"][0]["ranges"][0]["events"] == [{"introduced": "0"}, {"fixed": "1.6.0"}]
    assert r["affected"][0]["versions"] == ["1.4.0", "1.5.4"]
    assert r["database_specific"]["informational"] == "wrong-result"


@pytest.mark.parametrize("source, problem", [
    ("def cases(): ...\ndef observed(p): ...\ndef expected(p):\n    import numpy\n", "independent"),
    ("import pandas\ndef cases(): ...\ndef observed(p): ...\ndef expected(p): ...\n", "module-level"),
    ("def cases(): ...\ndef observed(p): ...\ndef expected(p): return h(p)\ndef h(p):\n    import scipy\n", "but h()"),
    ("def cases(): ...\ndef observed(p): return p\ndef expected(p): return observed(p)\n", "must not call observed"),
    ("def cases(): ...\ndef observed(p): return p._mgr\ndef expected(p): ...\n", "private"),
    ("def cases(): ...\ndef observed(p): ...\n", "expected() is missing"),
])
def test_evidence_rules(source, problem):
    assert any(problem in b for b in model.check_evidence(source, "pandas"))


def test_shipped_advisories_are_valid():
    root = Path(__file__).parents[1] / "advisories"
    assert {a.id: model.validate(a) for a in model.load_all(root) if model.validate(a)} == {}
