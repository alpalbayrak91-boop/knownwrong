import json
import subprocess
import sys
from datetime import date
from pathlib import Path

import pytest

_SRC = str(Path(__file__).resolve().parents[1] / "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

from knownwrong import cli, model, osv, scan  # noqa: E402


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
    ("from scipy import stats\nd = stats.pearson3(1)\nd.cdf(0, -1)", "likely"),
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
    ("pyproject.toml", '[project]\nname = "demo"\ndependencies = ["scipy==1.5.4"]\n'),
])
def test_lock_formats(tmp_path, name, text):
    (tmp_path / name).write_text(text)
    assert scan.find_versions(tmp_path) == ({"scipy": "1.5.4"}, name)


def test_pyproject_pins_and_venv_precedence(tmp_path):
    pyproject = tmp_path / "pyproject.toml"
    pyproject.write_text(
        '[project]\nname = "demo"\n'
        'dependencies = ["scipy==1.5.4", "numpy>=1.20", "scikit-learn==1.0.*", '
        '"pandas[excel]===1.1.5; python_version >= \'3.11\'"]\n'
        '[project.optional-dependencies]\nstats = ["statsmodels==0.14.0"]\n'
        '[dependency-groups]\ndev = [{include-group = "stats"}, "polars==0.20.0", "pytest>=8"]\n'
    )
    assert scan.versions_from_file(pyproject) == {
        "scipy": "1.5.4", "pandas": "1.1.5", "statsmodels": "0.14.0", "polars": "0.20.0"
    }
    venv_bin = tmp_path / ".venv" / "bin"
    venv_bin.mkdir(parents=True)
    (venv_bin / "python").symlink_to(sys.executable)
    _, source = scan.find_versions(tmp_path)
    assert source == ".venv"


def test_pyproject_dev_group_pin_does_not_shadow_active_venv_advisory(advisory, tmp_path, monkeypatch, capsys):
    advisory.path.joinpath("advisory.toml").write_text(
        'id = "KWR-2026-0001"\npackage = "scipy"\ntitle = "tttttttttttttttttttt"\n'
        'symbols = ["scipy.stats.pearson3.cdf"]\ncondition = "c"\nconsequence = "e"\n'
        'kind = "wrong probability"\ntypical = "some"\nissue = "https://x"\nfixes = ["https://y"]\n'
        'reported = 2020-01-01\nfixed = 2020-02-01\n'
    )
    active_venv = tmp_path / "active_venv"
    subprocess.run([sys.executable, "-m", "venv", "--without-pip", str(active_venv)], check=True)
    site_pkgs = next(active_venv.rglob("site-packages"))
    dist_info = site_pkgs / "scipy-1.5.4.dist-info"
    dist_info.mkdir(parents=True)
    (dist_info / "METADATA").write_text("Metadata-Version: 2.1\nName: scipy\nVersion: 1.5.4\n")

    proj = tmp_path / "sci_proj"
    proj.mkdir()
    pyproject = proj / "pyproject.toml"
    pyproject.write_text(
        '[project]\nname = "sci-proj"\nversion = "0.1.0"\n'
        'dependencies = ["scipy>=1.5"]\n'
        '[dependency-groups]\ndev = ["ruff==0.14.0"]\n'
    )
    (proj / "analysis.py").write_text("from scipy.stats import pearson3\npearson3.cdf(0, -1)\n")
    monkeypatch.setenv("VIRTUAL_ENV", str(active_venv))
    db_root = str(advisory.path.parents[1])

    # Taking pins strictly from pyproject.toml alone sees only ruff==0.14.0 (the pre-fix false-negative RC=0)
    rc_lock_only = cli.main(["--db", db_root, "check", "--lock", str(pyproject), "--json", str(proj)])
    assert rc_lock_only == 0
    assert json.loads(capsys.readouterr().out)["findings"] == []

    # Default check with active VIRTUAL_ENV must not let [dependency-groups] shadow unpinned scipy>=1.5
    rc_active = cli.main(["--db", db_root, "check", "--json", str(proj)])
    assert rc_active == 1
    payload = json.loads(capsys.readouterr().out)
    assert payload["versions_from"] == scan._env_python(active_venv)
    assert [(f["id"], f["package"], f["version"], f["level"]) for f in payload["findings"]] == [
        ("KWR-2026-0001", "scipy", "1.5.4", "likely")
    ]

    # Mixed manifest (one pinned non-scientific runtime dep + unpinned scipy>=1.5) must also backfill scipy from active venv
    pyproject.write_text(
        '[project]\nname = "sci-proj"\nversion = "0.1.0"\n'
        'dependencies = ["requests==2.32.0", "scipy>=1.5"]\n'
        '[dependency-groups]\ndev = ["ruff==0.14.0"]\n'
    )
    rc_mixed = cli.main(["--db", db_root, "check", "--json", str(proj)])
    assert rc_mixed == 1
    mixed_payload = json.loads(capsys.readouterr().out)
    assert mixed_payload["versions_from"] == f"pyproject.toml + {scan._env_python(active_venv)}"
    assert [(f["id"], f["package"], f["version"], f["level"]) for f in mixed_payload["findings"]] == [
        ("KWR-2026-0001", "scipy", "1.5.4", "likely")
    ]


def test_active_python_honors_own_venv_and_skips_tool_envs(tmp_path, monkeypatch):
    own_venv = tmp_path / "user_venv"
    (own_venv / "bin").mkdir(parents=True)
    (own_venv / "bin" / "python").symlink_to(sys.executable)
    monkeypatch.setenv("VIRTUAL_ENV", str(own_venv))
    monkeypatch.setattr(sys, "prefix", str(own_venv))
    assert scan.active_python() == str(own_venv / "bin" / "python")

    monkeypatch.delenv("VIRTUAL_ENV", raising=False)
    monkeypatch.delenv("CONDA_PREFIX", raising=False)
    assert scan._is_tool_env(Path("/home/u/.cache/uv/archive-v0/abc123"))
    assert scan._is_tool_env(Path("/home/u/.local/share/uv/tools/knownwrong"))
    assert scan._is_tool_env(Path("/home/u/.local/share/pipx/venvs/knownwrong"))
    assert not scan._is_tool_env(own_venv)
    assert scan.active_python() == sys.executable


def test_file_target_walks_up_to_enclosing_project_versions(advisory, tmp_path, capsys):
    advisory.path.joinpath("advisory.toml").write_text(
        'id = "KWR-2026-0001"\npackage = "scipy"\ntitle = "tttttttttttttttttttt"\n'
        'symbols = ["scipy.stats.pearson3.cdf"]\ncondition = "c"\nconsequence = "e"\n'
        'kind = "wrong probability"\ntypical = "some"\nissue = "https://x"\nfixes = ["https://y"]\n'
        'reported = 2020-01-01\nfixed = 2020-02-01\n'
    )
    outer = tmp_path / "outer"
    sub = outer / "subproj" / "src"
    sub.mkdir(parents=True)
    (outer / "uv.lock").write_text('[[package]]\nname = "scipy"\nversion = "1.12.0"\n')
    (outer / "subproj" / "requirements.txt").write_text("scipy==1.5.4\n")
    target = sub / "analysis.py"
    target.write_text("from scipy.stats import pearson3\npearson3.cdf(0, -1)\n")
    rc = cli.main(["--db", str(advisory.path.parents[1]), "check", "--json", str(target)])
    assert rc == 1
    payload = json.loads(capsys.readouterr().out)
    assert payload["versions_from"] == "requirements.txt"
    assert [f["id"] for f in payload["findings"] if f["level"] == "likely"] == ["KWR-2026-0001"]


def test_run_without_uv_fails_cleanly_before_network(advisory, monkeypatch, capsys):
    monkeypatch.setenv("PATH", "")
    rc = cli.main(["--db", str(advisory.path.parents[1]), "run", "KWR-2026-0001"])
    assert rc == 2
    err = capsys.readouterr().err
    assert "requires uv" in err and "Traceback" not in err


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


@pytest.mark.parametrize("symbol, code, level", [
    ("sklearn.model_selection.StratifiedGroupKFold.split", "cv = {0}(5)\nfor a, b in cv.split(X, y, g): ...", "likely"),
    ("sklearn.model_selection.StratifiedGroupKFold.split", "cv = Other(5)\ncv.split(X, y, g)", "maybe"),
    ("pandas.core.groupby.generic.DataFrameGroupBy.std", "df = pd.read_csv(f)\ndf.groupby('a').std()", "likely"),
    ("pandas.core.groupby.generic.DataFrameGroupBy.std", "df = pd.read_csv(f)\ndf.std()", "installed"),
    ("pandas.core.groupby.generic.DataFrameGroupBy.std", "df = pd.read_csv(f)\ndf.groupby('a')['b'].std()", "installed"),
    ("pandas.core.groupby.generic.DataFrameGroupBy.std", "x.std()", "maybe"),
    ("pandas.Series.str.match", "s = pd.Series(['a'])\ns.str.match('a')", "likely"),
    ("pandas.Series.str.match", "pd.DataFrame(d)['a'].fillna('').str.match('a')", "likely"),
    ("pandas.core.window.rolling.Rolling.sum", "pd.Series(x).rolling(3).sum()", "likely"),
    ("pandas.Series.__add__", "s = pd.Series(x)\ns + 1", "likely"),
    ("pandas.Series.__add__", "1 + 1", "installed"),
    ("pandas.arrays.SparseArray.__getitem__", "a = pd.arrays.SparseArray([1])\na[m]", "likely"),
    ("polars.Expr.list.unique", "df.select(pl.col('a').list.unique())", "likely"),
    ("polars.LazyFrame.head", "pl.DataFrame(d).lazy().filter(c).head(3)", "likely"),
    ("polars.LazyFrame.head", "pl.DataFrame(d).head(3)", "installed"),
    ("pandas.DataFrame", "pd.DataFrame(m)", "likely"),
    ("scipy.sparse.csc_matrix.argmin", "sp.csc_matrix(m).argmin()", "likely"),
    ("scipy.stats.truncnorm.var", "st.truncnorm(a, b).var()", "likely"),
    ("scipy.stats.truncnorm.var", "st.norm(a, b).var()", "installed"),
    ("statsmodels.discrete.discrete_model.MultinomialResults.wald_test", "sm.MNLogit(y, x).fit(disp=0).wald_test(r)", "likely"),
    ("pandas.DataFrame.loc.__setitem__", "df = pd.read_csv(f)\ndf.loc[m, 'a'] = 1", "likely"),
    ("pandas.DataFrame.loc.__setitem__", "df = pd.read_csv(f)\ndf['a'] = df.loc[m, 'b']", "installed"),
    ("pandas.DataFrame.__setitem__", "df = pd.read_csv(f)\ndf.loc[m, 'a'] = 1", "installed"),
    ("pandas.tseries.offsets.BusinessHour.__rsub__", "t = pd.Timestamp(x)\nt - 2 * pd.offsets.BusinessHour()", "likely"),
    ("pandas.tseries.offsets.BusinessHour.__rsub__", "t = pd.Timestamp(x)\nt - pd.offsets.BusinessHour(2)", "likely"),
])
def test_receiver_types(advisory, symbol, code, level):
    from dataclasses import replace
    head = "import pandas as pd, polars as pl, statsmodels.api as sm, scipy.sparse as sp, scipy.stats as st\n"
    head += "from sklearn.model_selection import StratifiedGroupKFold\n"
    packages, calls = scan.calls_in(head + code.replace("{0}", symbol.split(".")[-2]), "x.py")
    assert scan.match(replace(advisory, symbols=(symbol,)), packages, calls)[0] == level


@pytest.mark.parametrize("a, b, same", [
    ("statsmodels.stats.proportion.proportions_ztest", "statsmodels.api.stats.proportions_ztest", True),
    ("pandas.core.window.rolling.Rolling.sum", "pandas.Rolling.sum", True),
    ("scipy.signal.resample", "scipy.stats.resample", False), ("numpy.mean", "scipy.mean", False),
    ("scipy.stats.pearson3.cdf", "scipy.stats.norm.cdf", False), ("scipy.stats.mstats.pearsonr", "scipy.stats.pearsonr", False),
    ("numpy.ma.median", "numpy.median", False), ("pandas.merge", "pandas.concat", False),
])
def test_re_exports(a, b, same):
    from knownwrong.infer import same_callable
    assert same_callable(a, b) is same


def test_unpacked_keywords_may_contain_anything(advisory):
    from dataclasses import replace
    packages, calls = scan.calls_in("import pandas as pd\npd.merge(a, b, **kw)", "x.py")
    assert scan.match(replace(advisory, symbols=("pandas.merge",), keywords={"how": "left"}), packages, calls)[0] == "likely"
