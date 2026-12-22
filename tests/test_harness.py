import json
import subprocess
import sys

import pytest

from knownwrong import harness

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
    ("1 // 0 if p == 1 else 20", "fixed"),            # raising instead of answering wrongly is a fix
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
