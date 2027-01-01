import importlib.util
import sys
from pathlib import Path

_SRC = str(Path(__file__).resolve().parents[1] / "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

from knownwrong import model, scan  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def _ads_by_id():
    return {a.id: a for a in model.load_all(ROOT / "advisories")}


def _load_rule(adv):
    spec = importlib.util.spec_from_file_location(f"rule_{adv.id}", adv.path / "rule.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_sgkf_positional_and_non_bool_shuffle_classification():
    a = _ads_by_id()["KWR-2026-0049"]
    pos_true = "from sklearn.model_selection import StratifiedGroupKFold\nStratifiedGroupKFold(5, True, 42)\n"
    assert scan.match(a, *scan.calls_in(pos_true, "t.py"))[0] == "likely"

    pos_var = "from sklearn.model_selection import StratifiedGroupKFold\nStratifiedGroupKFold(5, flag)\n"
    assert scan.match(a, *scan.calls_in(pos_var, "t.py"))[0] == "likely"

    pos_false = "from sklearn.model_selection import StratifiedGroupKFold\nStratifiedGroupKFold(5, False)\n"
    assert scan.match(a, *scan.calls_in(pos_false, "t.py"))[0] == "installed"

    pos_default = "from sklearn.model_selection import StratifiedGroupKFold\nStratifiedGroupKFold(5)\n"
    assert scan.match(a, *scan.calls_in(pos_default, "t.py"))[0] == "installed"

    # Integer positional second argument (e.g. mistakenly passing random_state=42 or 1) is not bool True
    for bad_int in ("42", "1", "0"):
        src = f"from sklearn.model_selection import StratifiedGroupKFold\nStratifiedGroupKFold(5, {bad_int})\n"
        assert scan.match(a, *scan.calls_in(src, "t.py"))[0] == "installed"


def test_cov_rowvar_zero_and_false_parity():
    a = _ads_by_id()["KWR-2026-0176"]
    rmod = _load_rule(a)
    base = {"fn": "cov", "data": [[1.0, 2.0, 3.0]], "dtype": "float64", "bias": False, "ddof": None}
    assert rmod.applies({**base, "rowvar": False}) is True
    assert rmod.applies({**base, "rowvar": 0}) is True
    assert rmod.applies({**base, "rowvar": True}) is False
    assert rmod.applies({**base, "rowvar": 1}) is False

    for hit_call in ("np.cov(x, rowvar=False)", "np.cov(x, rowvar=0)", "np.cov(x, None, 0)", "np.corrcoef(x, rowvar=0)"):
        lvl, _ = scan.match(a, *scan.calls_in(f"import numpy as np\n{hit_call}\n", "t.py"))
        assert lvl == "called", hit_call

    for safe_call in ("np.cov(x)", "np.cov(x, rowvar=True)", "np.cov(x, rowvar=1)", "np.cov(x, None, 1)"):
        lvl, _ = scan.match(a, *scan.calls_in(f"import numpy as np\n{safe_call}\n", "t.py"))
        assert lvl == "installed", safe_call


def test_series_rank_first_descending_is_caught():
    a = _ads_by_id()["KWR-2026-0299"]
    rmod = _load_rule(a)
    vals = [3e-20, 0.04, None, 7e-16, 0.5]
    assert rmod.applies({"dtype": "Float64", "method": "first", "ascending": False, "values": vals}) is True
    assert rmod.applies({"dtype": "Float64", "method": "first", "ascending": True, "values": vals}) is False

    src = "import pandas as pd\ns = pd.Series([1.0], dtype='Float64')\ns.rank(method='min', ascending=False)\n"
    lvl, _ = scan.match(a, *scan.calls_in(src, "t.py"))
    assert lvl == "called"


def test_remediated_core_siblings_and_prose_hygiene():
    ads = _ads_by_id()

    # Non-existent / unaffected symbols removed
    assert not any("SeriesGroupBy" in s for s in ads["KWR-2026-0017"].symbols)
    assert "polars.Series.rolling_quantile_by" not in ads["KWR-2026-0182"].symbols

    # Everyday affected siblings added and matched statically
    assert {"pandas.core.groupby.DataFrameGroupBy.skew", "pandas.core.groupby.DataFrameGroupBy.mad",
            "pandas.core.groupby.DataFrameGroupBy.aggregate"}.issubset(ads["KWR-2026-0017"].symbols)
    assert {"xarray.Variable.mean", "xarray.core.groupby.DataArrayGroupBy.mean",
            "xarray.core.rolling.DataArrayCoarsen.mean"}.issubset(ads["KWR-2026-0029"].symbols)
    assert "statsmodels.tsa.ardl.UECMResults.test_heteroskedasticity" in ads["KWR-2026-0055"].symbols
    assert "pandas.core.groupby.DataFrameGroupBy.corr" in ads["KWR-2026-0063"].symbols
    assert "pandas.CategoricalIndex.join" in ads["KWR-2026-0083"].symbols
    assert "statsmodels.distributions.copula.archimedean.FrankCopula.fit_corr_param" in ads["KWR-2026-0173"].symbols
    assert {"sympy.series", "sympy.limit"}.issubset(ads["KWR-2026-0222"].symbols)
    assert "sympy.Limit.doit" in ads["KWR-2026-0245"].symbols
    assert {"sympy.gcd_list", "sympy.lcm_list", "sympy.cofactors"}.issubset(ads["KWR-2026-0283"].symbols)

    # Static scanner hits on newly added siblings
    ci_src = "import pandas as pd\nci1 = pd.CategoricalIndex(['a', 'b'])\nci2 = pd.CategoricalIndex(['b', 'a'])\nci1.join(ci2)\n"
    assert scan.match(ads["KWR-2026-0083"], *scan.calls_in(ci_src, "t.py"))[0] == "called"

    fc_src = "from statsmodels.distributions.copula.archimedean import FrankCopula\nFrankCopula().fit_corr_param(u)\n"
    assert scan.match(ads["KWR-2026-0173"], *scan.calls_in(fc_src, "t.py"))[0] == "called"

    lim_src = "import sympy as sp\nsp.Limit.doit(lim)\n"
    assert scan.match(ads["KWR-2026-0245"], *scan.calls_in(lim_src, "t.py"))[0] == "called"

    gcd_src = "import sympy as sp\nsp.gcd_list([f, g])\n"
    assert scan.match(ads["KWR-2026-0283"], *scan.calls_in(gcd_src, "t.py"))[0] == "called"

    # False prose claims / leaked internal keys / permuted-index disclosure
    assert "unaffected" not in ads["KWR-2026-0125"].workaround.lower()
    assert ".cast(pl.Binary).cast(pl.String)" in ads["KWR-2026-0125"].workaround
    assert "unit parameter" not in ads["KWR-2026-0223"].condition.lower()
    assert "reset_index(drop=True)" in ads["KWR-2026-0310"].workaround
    assert "2.3.3" in ads["KWR-2026-0310"].limits

    remediated = [
        "KWR-2026-0014", "KWR-2026-0017", "KWR-2026-0029", "KWR-2026-0049", "KWR-2026-0055",
        "KWR-2026-0063", "KWR-2026-0083", "KWR-2026-0104", "KWR-2026-0123", "KWR-2026-0125",
        "KWR-2026-0172", "KWR-2026-0173", "KWR-2026-0176", "KWR-2026-0182", "KWR-2026-0186",
        "KWR-2026-0222", "KWR-2026-0223", "KWR-2026-0235", "KWR-2026-0245", "KWR-2026-0283",
        "KWR-2026-0299", "KWR-2026-0304", "KWR-2026-0310",
    ]
    for aid in remediated:
        adv = ads[aid]
        assert len(adv.title) <= 110, aid
        assert len(adv.condition.split()) <= 50, aid
