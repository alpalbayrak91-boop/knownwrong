import json
import sys
from pathlib import Path

_SRC = str(Path(__file__).resolve().parents[1] / "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

from knownwrong import cli, describe, harness, model, report  # noqa: E402


def _make_entry(db: Path, aid: str, verified: bool, prose_marker: str) -> Path:
    d = db / "scipy" / aid
    d.mkdir(parents=True)
    (d / "advisory.toml").write_text(
        f'id = "{aid}"\n'
        'package = "scipy"\n'
        f'title = "{prose_marker} title string long enough"\n'
        'symbols = ["scipy.stats.pearson3.cdf"]\n'
        f'condition = "{prose_marker} prose condition"\n'
        f'consequence = "{prose_marker} prose consequence"\n'
        f'workaround = "{prose_marker} prose workaround"\n'
        'kind = "wrong probability"\n'
        'typical = "some"\n'
        f"verified = {'true' if verified else 'false'}\n"
        'issue = "https://example.invalid/1"\n'
        'fixes = ["https://example.invalid/2"]\n'
        "reported = 2020-01-01\n"
        "fixed = 2020-02-01\n"
    )
    (d / "cases.py").write_text(
        "def cases():\n"
        "    return [('neg', True, {'skew': -1.0}), ('pos', False, {'skew': 1.0})]\n"
        "def observed(p):\n"
        "    return 0.9 if p['skew'] < 0 else 0.1\n"
        "def expected(p):\n"
        "    return 0.1\n"
    )
    (d / "rule.py").write_text(
        "def sample(rng):\n"
        "    s = rng.choice([-2.0, -1.0, -0.5, 0.5, 1.0, 2.0])\n"
        "    return {'skew': s + rng.randint(0, 500) * 1e-6}\n"
        "def applies(p):\n"
        "    return p['skew'] < 0\n"
        "def workaround(p):\n"
        "    return 0.1\n"
    )
    (d / "example.py").write_text("from scipy.stats import pearson3\nprint(pearson3.cdf(0, -1))\n")
    (d / "measured.json").write_text(json.dumps({
        "first_affected": "1.4.0",
        "last_affected": "1.5.4",
        "first_fixed": "1.6.0",
        "example_release": "1.5.4",
        "releases": {
            "1.4.0": {"verdict": "affected", "python": "3.11"},
            "1.5.4": {"verdict": "affected", "python": "3.11"},
            "1.6.0": {"verdict": "fixed", "python": "3.11"},
        },
        "example": [{"name": "neg", "trigger": True, "outcome": "wrong", "observed": "0.9", "expected": "0.1"}],
    }))
    (d / "tested.json").write_text(json.dumps({
        "affected": {
            "version": "1.5.4",
            "verdict": "affected",
            "rule": {
                "tested": 100,
                "condition": {"applies": {"wrong": 50}, "other": {"right": 50}},
                "workaround": {"right": 50},
                "wrong_without_warning": 50,
            },
            "example": {"ok": True, "output": "0.9900\n"},
        },
        "fixed": {
            "version": "1.6.0",
            "verdict": "fixed",
            "rule": {
                "tested": 100,
                "condition": {"applies": {"right": 50}, "other": {"right": 50}},
                "workaround": {"right": 50},
                "wrong_without_warning": 0,
            },
            "example": {"ok": True, "output": "0.0100\n"},
        },
    }))
    return d


def test_check_uses_verified_core_and_prints_code_generated_text(tmp_path, capsys):
    db = tmp_path / "advisories"
    _make_entry(db, "KWR-2026-0001", verified=True, prose_marker="PROSE_SECRET_CORE")
    _make_entry(db, "KWR-2026-0002", verified=False, prose_marker="PROSE_SECRET_UNVER")

    proj = tmp_path / "proj"
    proj.mkdir()
    (proj / "requirements.txt").write_text("scipy==1.5.4\n")
    (proj / "app.py").write_text("from scipy.stats import pearson3\npearson3.cdf(0.0, -1.0)\n")

    rc = cli.main(["--db", str(db), "check", str(proj)])
    out = capsys.readouterr().out
    assert rc == 1
    assert "KWR-2026-0001" in out
    assert "KWR-2026-0002" not in out
    assert "1 in unverified entries (--unverified)" in out
    # Output must come from code/measurements, never from freehand prose sentences in advisory.toml
    assert "PROSE_SECRET_CORE" not in out
    assert "scipy.stats.pearson3.cdf" in out
    assert "skew < 0" in out
    assert "1.5.4: 0.9900  |  1.6.0: 0.0100" in out

    rc_all = cli.main(["--db", str(db), "check", "--unverified", str(proj)])
    out_all = capsys.readouterr().out
    assert rc_all == 1
    assert "KWR-2026-0001" in out_all and "KWR-2026-0002" in out_all
    assert "[UNVERIFIED]" in out_all

    ads = model.load_all(db)
    assert [a.id for a in report.sample(ads, 10, seed=1)] == ["KWR-2026-0001"]
    assert [a.id for a in report.sample(ads, 10, seed=1, include_unverified=True)] == [
        "KWR-2026-0001", "KWR-2026-0002",
    ]
    st = report.stats(ads)
    assert st["verified"] == 1 and st["unverified"] == 1


def test_blind_differential_gate_catches_condition_and_workaround_divergence(tmp_path):
    db = tmp_path / "advisories"
    d = _make_entry(db, "KWR-2026-0001", verified=True, prose_marker="M")

    blind_ok = tmp_path / "blind_ok.py"
    blind_ok.write_text("def applies(p):\n    return p['skew'] < 0.0\ndef workaround(p):\n    return 0.1\n")
    res_ok = harness.run_rule(str(d / "cases.py"), str(d / "rule.py"), 120, 1, None, str(blind_ok))
    assert model.blind_problems({"affected": {"version": "1.5.4", "rule": res_ok}}) == []

    blind_narrow = tmp_path / "blind_narrow.py"
    blind_narrow.write_text("def applies(p):\n    return p['skew'] < -1.0\ndef workaround(p):\n    return 0.1\n")
    res_narrow = harness.run_rule(str(d / "cases.py"), str(d / "rule.py"), 120, 1, None, str(blind_narrow))
    probs_narrow = model.blind_problems({"affected": {"version": "1.5.4", "rule": res_narrow}})
    assert len(probs_narrow) == 1 and "text-derived applies() disagrees" in probs_narrow[0]

    blind_bad_wa = tmp_path / "blind_bad_wa.py"
    blind_bad_wa.write_text("def applies(p):\n    return p['skew'] < 0.0\ndef workaround(p):\n    return 0.9\n")
    res_bad_wa = harness.run_rule(str(d / "cases.py"), str(d / "rule.py"), 120, 1, None, str(blind_bad_wa))
    probs_wa = model.blind_problems({"affected": {"version": "1.5.4", "rule": res_bad_wa}})
    assert len(probs_wa) == 1 and "text-derived workaround() fails" in probs_wa[0]


def test_describe_renders_real_advisory_from_ast():
    root = Path(__file__).resolve().parents[1] / "advisories"
    a = next(x for x in model.load_all(root) if x.id == "KWR-2026-0001")
    assert "scipy.stats.pearson3." in describe.code_heading(a)
    assert "->" in describe.code_applies(a)
    assert "rule.py" in describe.code_workaround(a)


def test_verified_core_matches_blind_text_rules():
    import importlib.util
    import random
    from collections import Counter

    repo = Path(__file__).resolve().parents[1]
    blind_dir = repo / "audits" / "blind-2027-01-01"
    core = [a for a in model.load_all(repo / "advisories") if a.verified and not a.withdrawn]
    assert len(core) == 64
    counts = Counter(a.package for a in core)
    assert max(counts.values()) <= 8

    for adv in core:
        bfile = blind_dir / f"{adv.id}.py"
        assert bfile.exists(), f"missing blind rule for {adv.id}"
        rspec = importlib.util.spec_from_file_location(f"r_{adv.id}", adv.path / "rule.py")
        rmod = importlib.util.module_from_spec(rspec)
        rspec.loader.exec_module(rmod)
        bspec = importlib.util.spec_from_file_location(f"b_{adv.id}", bfile)
        bmod = importlib.util.module_from_spec(bspec)
        bspec.loader.exec_module(bmod)
        rng = random.Random(20270101)
        for i in range(400):
            payload = rmod.sample(rng)
            assert bool(rmod.applies(payload)) == bool(bmod.applies(payload)), (
                f"{adv.id} draw {i} applies mismatch on {payload!r}"
            )


def test_scan_fixes_phantom_attribute_calls_and_prunes_core_near_misses(tmp_path, capsys):
    from knownwrong import scan

    repo = Path(__file__).resolve().parents[1]
    all_ads = [a for a in model.load_all(repo / "advisories") if not a.withdrawn]
    core = [a for a in all_ads if a.verified]

    # 1. Zero duplicate phantom attribute calls on method calls across all 64 Core example.py files
    for a in core:
        src = (a.path / "example.py").read_text()
        pkgs, calls = scan.calls_in(src, "example.py")
        lvl, hits = scan.match(a, pkgs, calls)
        assert lvl in ("likely", "called"), f"Core {a.id} missed its own example.py ({lvl})"
        # No single line should emit both `obj.m(...)` and phantom `obj.m`
        by_line: dict[int, list[str]] = {}
        for h in hits:
            by_line.setdefault(h.line, []).append(h.text)
        for ln, texts in by_line.items():
            assert not any(t + "(" in other for t in texts for other in texts if t != other), (
                f"{a.id} line {ln} has phantom attribute hit: {texts}"
            )

    # 2. End-to-end `knownwrong check` on 20 safe near-miss calls across all 9 Core packages -> 0 findings, exit 0
    locks = []
    for pkg in sorted({a.package for a in core}):
        # Pick a version that affects as many Core entries of `pkg` as possible
        pkg_core = [a for a in core if a.package == pkg]
        cand_vers = {v for a in pkg_core for v in a.affected_versions()}
        best_v = max(cand_vers, key=lambda v: sum(bool(a.affects(v)) for a in pkg_core))
        locks.append(f"{pkg}=={best_v}")

    proj = tmp_path / "safe_proj"
    proj.mkdir()
    (proj / "requirements.txt").write_text("\n".join(locks) + "\n")
    (proj / "pipeline.py").write_text(
        "import networkx as nx\n"
        "import numpy as np\n"
        "import pandas as pd\n"
        "import polars as pl\n"
        "import sympy as sp\n"
        "import xarray as xr\n"
        "from scipy.linalg import eigh\n"
        "from scipy.stats import fisher_exact, levene, pearsonr\n"
        "from sklearn.linear_model import BayesianRidge\n"
        "from sklearn.manifold import MDS\n"
        "from sklearn.model_selection import StratifiedGroupKFold\n"
        "from statsmodels.stats.proportion import power_proportions_2indep\n"
        "\n"
        "df = pd.DataFrame({'a': ['x', 'y'], 'b': ['u', 'v'], 'v': [1.0, 2.0]})\n"
        "_ = df.pivot_table(index='a', columns='b', values='v')\n"
        "_ = df.corr()\n"
        "_ = df.corr('pearson')\n"
        "s = pd.Series([1.0, 2.0])\n"
        "_ = s.rank(method='first')\n"
        "_ = s.rank(0, 'first')\n"
        "_ = pearsonr([1.0, 2.0, 3.0], [3.0, 2.0, 1.0])\n"
        "_ = pearsonr([1.0, 2.0, 3.0], [3.0, 2.0, 1.0], alternative='two-sided')\n"
        "_ = levene([1.0, 2.0], [2.0, 3.0], center='median')\n"
        "_ = fisher_exact([[10, 20], [30, 40]], 'less')\n"
        "_ = eigh(np.eye(2))\n"
        "_ = eigh(np.eye(2), np.eye(2), type=1)\n"
        "G = nx.Graph([(0, 1), (1, 2)])\n"
        "_ = nx.degree_assortativity_coefficient(G)\n"
        "ps = pl.Series('x', [1.0, 2.0, 3.0])\n"
        "_ = ps.rolling_quantile(0.5, 'linear', 2)\n"
        "_ = MDS(n_components=2).fit_transform(np.zeros((4, 2)))\n"
        "_ = StratifiedGroupKFold(n_splits=3)\n"
        "_ = BayesianRidge().predict(np.zeros((4, 2)))\n"
        "_ = power_proportions_2indep(0.1, 0.2, 100, ratio=1.0)\n"
        "da = xr.DataArray([1.0, 2.0], coords={'x': [0.5, 1.5]}, dims=['x'])\n"
        "_ = da.groupby_bins('x', [0, 1, 2])\n"
        "k = sp.Symbol('k')\n"
        "_ = (1 / k).evalf(20)\n"
        "_ = sp.Sum(1 / k**2, (k, 1, sp.oo)).expand(basic=False)\n"
    )

    rc = cli.main(["--db", str(repo / "advisories"), "check", "--json", str(proj)])
    payload = json.loads(capsys.readouterr().out)
    active_hits = [f for f in payload["findings"] if f["level"] in ("likely", "called")]
    assert rc == 0, f"Expected exit 0 on safe near-miss calls, got rc={rc}: {active_hits}"
    assert active_hits == [], f"Expected 0 active findings on safe near-miss calls, got: {active_hits}"

    # Verify positional binding also catches true positive `df.corr('kendall')`
    (proj / "bad_corr.py").write_text(
        "import pandas as pd\n"
        "df = pd.DataFrame({'a': [1, 2], 'b': [2, 1]})\n"
        "_ = df.corr('kendall')\n"
    )
    a063 = next(a for a in core if a.id == "KWR-2026-0063")
    (proj / "requirements.txt").write_text(f"pandas=={a063.measured['last_affected']}\n")
    rc_bad = cli.main(["--db", str(repo / "advisories"), "check", "--json", str(proj)])
    bad_payload = json.loads(capsys.readouterr().out)
    hit_ids = [f["id"] for f in bad_payload["findings"] if f["level"] == "likely"]
    assert rc_bad == 1 and "KWR-2026-0063" in hit_ids
