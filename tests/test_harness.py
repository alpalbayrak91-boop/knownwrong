import json
import subprocess
import sys
from pathlib import Path

import pytest

_SRC = str(Path(__file__).resolve().parents[1] / "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

from knownwrong import harness, model  # noqa: E402

GOOD = '''
def cases():
    return [("t", True, 1), ("n", False, 2)]
def observed(p):
    return {observed}
def expected(p):
    return p * 10
'''


def run(tmp_path, observed):
    f = tmp_path / "cases.py"
    f.write_text(GOOD.replace("{observed}", observed))
    return harness.run(str(f))


@pytest.mark.parametrize("observed, verdict", [
    ("p * 10", "fixed"),
    ("p * 10 if p == 2 else 11", "affected"),
    ("11", "imprecise"),
    ("p.missing", "missing"),
    ("1 // 0 if p == 1 else 20", "raises"),           # no wrong value any more, but not the right one either
    ("object()", "broken"),                           # evidence must return plain data
])
def test_verdicts(tmp_path, observed, verdict):
    assert run(tmp_path, observed)["verdict"] == verdict


def test_partial(tmp_path):
    f = tmp_path / "cases.py"
    source = GOOD.replace('("t", True, 1)', '("t", True, 1), ("u", True, 3)')
    f.write_text(source.replace("{observed}", "p * 10 if p != 1 else 0"))
    assert harness.run(str(f))["verdict"] == "partial"


def test_one_sided_evidence_is_rejected(tmp_path):
    f = tmp_path / "cases.py"
    f.write_text(GOOD.replace(', ("n", False, 2)', "").replace("{observed}", "0"))
    assert harness.run(str(f))["verdict"] == "broken"


@pytest.mark.parametrize("a, b, same", [
    (1, 1, True), (1, 2, False), (1, 1.0, True), (0.1 + 0.2, 0.3, True), (0.0, 1e-12, False),
    (float("nan"), float("nan"), True), (float("nan"), 1.0, False), (float("inf"), float("inf"), True),
    (True, 1, False), ([1, [2.0]], (1, [2.0]), True), ({"a": 1}, {"a": 1}, True), ({"a": 1}, {"b": 1}, False),
    (1 + 2j, 1 + 2j, True), (None, 0, False), ("a", "a", True), (2 ** 60, 2 ** 60 + 1, False),
])
def test_default_same(a, b, same):
    assert harness.default_same(a, b) is same


def test_warnings_are_recorded(tmp_path):
    f = tmp_path / "cases.py"
    f.write_text(GOOD.replace("return {observed}", "import warnings; warnings.warn('careful', RuntimeWarning); return 11"))
    assert harness.run(str(f))["cases"][0]["warnings"] == ["RuntimeWarning: careful"]


def test_runs_as_a_plain_script(tmp_path):
    f = tmp_path / "cases.py"
    f.write_text(GOOD.replace("{observed}", "p * 10"))
    out = subprocess.run([sys.executable, "-I", harness.__file__, str(f)], capture_output=True, text=True, check=True).stdout
    assert json.loads(out.removeprefix("KNOWNWRONG "))["verdict"] == "fixed"


RULE = """
def sample(rng):
    return rng.randrange(1000)
def applies(p):
    return {applies}
def workaround(p):
    return {workaround}
"""


@pytest.mark.parametrize("applies, workaround, problems", [
    ("p % 2 == 1", "p * 10", []),
    ("p % 4 == 1", "p * 10", ["too narrow"]),
    ("p % 2 == 1 or p > 500", "p * 10", ["too broad"]),
    ("p % 2 == 1", "p * 10 if p < 900 else 0", ["workaround fails"]),
    ("p == 1", "p * 10", ["too few", "too narrow"]),
])
def test_rule(tmp_path, applies, workaround, problems):
    (tmp_path / "cases.py").write_text(GOOD.replace("{observed}", "p * 10 if p % 2 == 0 else 11"))
    (tmp_path / "rule.py").write_text(RULE.replace("{applies}", applies).replace("{workaround}", workaround))
    assert not model.check_rule((tmp_path / "rule.py").read_text())
    r = harness.run_rule(str(tmp_path / "cases.py"), str(tmp_path / "rule.py"), 300)
    found = model.rule_problems({"affected": {"version": "1", "rule": r}})
    assert r["tested"] == 300 and len(found) == len(problems) and all(p in f for p, f in zip(problems, found, strict=True)), found


def test_rule_checks_the_fixed_release_too(tmp_path):
    (tmp_path / "cases.py").write_text(GOOD.replace("{observed}", "p * 10 if p % 2 == 0 else 11"))
    (tmp_path / "rule.py").write_text(RULE.replace("{applies}", "p % 2 == 1").replace("{workaround}", "p * 10"))
    r = harness.run_rule(str(tmp_path / "cases.py"), str(tmp_path / "rule.py"), 300)
    found = model.rule_problems({"affected": {"version": "1", "rule": r}, "fixed": {"version": "2", "rule": r}})
    assert len(found) == 1 and "still wrong on 2" in found[0]


def test_a_failing_rule_is_reported(tmp_path):
    (tmp_path / "cases.py").write_text(GOOD.replace("{observed}", "p * 10"))
    (tmp_path / "rule.py").write_text("def sample(rng):\n    return object()\ndef applies(p):\n    return True\n")
    assert "plain Python data" in harness.run_rule(str(tmp_path / "cases.py"), str(tmp_path / "rule.py"))["error"]


@pytest.mark.parametrize("source, problem", [
    ("def sample(rng): ...\n", "applies() is missing"),
    ("def sample(rng): ...\ndef applies(p):\n    import numpy\n", "independent"),
    ("def sample(rng): ...\ndef applies(p): ...\ndef workaround(p): return p._x\n", "private"),
    ("def sample(rng): ...\ndef applies(p): ...\ndef workaround(p): return 1 if applies(p) else 2\n", "must not compute"),
])
def test_rule_source(source, problem):
    assert any(problem in b for b in model.check_rule(source))


def test_a_reviewer_can_bring_other_inputs(tmp_path):
    (tmp_path / "cases.py").write_text(GOOD.replace("{observed}", "p * 10 if p % 2 == 0 or p > 5000 else 11"))
    (tmp_path / "rule.py").write_text(RULE.replace("{applies}", "p % 2 == 1").replace("{workaround}", "p * 10"))
    (tmp_path / "mine.py").write_text("def sample(rng):\n    return rng.randrange(10000)\n")
    paths = [str(tmp_path / f) for f in ("cases.py", "rule.py", "mine.py")]
    assert not model.rule_problems({"affected": {"version": "1", "rule": harness.run_rule(*paths[:2])}})
    attacked = harness.run_rule(*paths[:2], 400, 1, paths[2])
    assert "too broad" in model.rule_problems({"affected": {"version": "1", "rule": attacked}})[0]


def test_an_entry_may_explain_lucky_results(tmp_path):
    (tmp_path / "cases.py").write_text(GOOD.replace("{observed}", "p * 10 if p % 2 == 0 else 11"))
    (tmp_path / "rule.py").write_text(RULE.replace("{applies}", "p % 2 == 1 or p > 500").replace("{workaround}", "p * 10"))
    t = {"affected": {"version": "1", "rule": harness.run_rule(str(tmp_path / "cases.py"), str(tmp_path / "rule.py"))}}
    assert "too broad" in model.rule_problems(t)[0] and not model.rule_problems(t, right_by_chance=True)


@pytest.mark.parametrize("category, told", [("DeprecationWarning", False), ("PerformanceWarning", False), ("UserWarning", True)])
def test_only_warnings_about_the_value_count(tmp_path, category, told):
    f = tmp_path / "cases.py"
    source = "class PerformanceWarning(Warning):\n    pass\n\n" + GOOD.replace(
        "return {observed}", f"import warnings; warnings.warn('x', {category}); return 11")
    f.write_text(source)
    assert ("warnings" in harness.run(str(f))["cases"][0]) is told


@pytest.mark.parametrize("when, silent", [("True", 200), ("p % 2 == 1", 0)])
def test_a_warning_that_always_comes_tells_nothing(tmp_path, when, silent):
    body = f"import warnings\n    if {when}:\n        warnings.warn('x', UserWarning)\n    return p * 10 if p % 2 == 0 else 11"
    (tmp_path / "cases.py").write_text(GOOD.replace("return {observed}", body))
    (tmp_path / "rule.py").write_text(RULE.replace("{applies}", "p % 2 == 1").replace("{workaround}", "p * 10").replace("1000", "400"))
    r = harness.run_rule(str(tmp_path / "cases.py"), str(tmp_path / "rule.py"), 400)
    assert r["condition"]["applies"] == {"wrong": 200} and r["wrong_without_warning"] == silent
