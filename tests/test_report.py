import csv
import json
import sys
from pathlib import Path

from knownwrong import cli, measure, model, report, scan

ROOT = Path(__file__).parents[1]


def test_evidence_does_not_share_a_process(tmp_path):
    """Two entries that change the same global state must not see each other. This once gave wrong version ranges."""
    ads = []
    source = ("import sys\n"
              "def cases():\n    return [('t', True, 1), ('n', False, 2)]\n"
              "def expected(p):\n    return 0\n"
              "def observed(p):\n    n = getattr(sys, 'kw_seen', 0)\n    sys.kw_seen = 1 if p == 2 else n\n"
              "    return n if p == 1 else 0\n")
    for i in ("a", "b"):
        (tmp_path / i).mkdir()
        (tmp_path / i / "cases.py").write_text(source)
        ads.append(tmp_path / i / "cases.py")
    assert [measure._run(Path(sys.executable), f, 60)["verdict"] for f in ads] == ["fixed", "fixed"]


def test_a_crashing_or_hanging_file_is_broken(tmp_path):
    f = tmp_path / "cases.py"
    f.write_text("import os\nos._exit(3)\n")
    assert measure._run(Path(sys.executable), f, 60) == {"verdict": "broken", "error": "exit code 3", "cases": []}
    f.write_text("while True: pass\n")
    assert measure._run(Path(sys.executable), f, 1)["error"] == "timeout"


def test_stats_and_audit_agreement(tmp_path):
    d = report.stats(model.load_all(ROOT / "advisories"))
    assert d["advisories"] == sum(d["by_package"].values()) >= d["measured"] > 0
    (tmp_path / "a.csv").write_text("id,verdict\nx,accept\ny,fix\n")
    (tmp_path / "b.csv").write_text("id,verdict\nx,accept\ny,reject\nz,fix\n")
    counts, overlap = report.audits(tmp_path)
    assert counts == {"a": {"accept": 1, "fix": 1}, "b": {"accept": 1, "fix": 1, "reject": 1}}
    assert overlap == {"entries": 2, "same_verdict": 1}


def test_shipped_audits_name_real_entries():
    ids = {a.id for a in model.load_all(ROOT / "advisories")}
    for f in (x for x in (ROOT / "audits").glob("*.csv") if not x.stem.endswith("-sample")):
        rows = list(csv.reader(f.read_text().splitlines()))[1:]
        assert rows and all(r[0] in ids and r[2] in ("accept", "fix", "reject", "major", "minor", "clean") for r in rows)


def test_sample_can_be_drawn_again():
    ads = model.load_all(ROOT / "advisories")
    assert report.sample(ads, 20, 7) == report.sample(ads[::-1], 20, 7) != report.sample(ads, 20, 8)


def test_active_environment_is_used_without_a_lock_file(tmp_path, monkeypatch):
    env = tmp_path / "env"
    (env / "bin").mkdir(parents=True)
    (env / "bin" / "python").symlink_to(sys.executable)
    monkeypatch.setenv("VIRTUAL_ENV", str(env))
    versions, source = scan.find_versions(tmp_path)
    assert source == str(env / "bin" / "python") and versions


def test_quickstart_example(capsys):
    assert cli.main(["check", "--json", str(ROOT / "examples" / "quickstart")]) == 1
    found = json.loads(capsys.readouterr().out)["findings"]
    assert [f["id"] for f in found if f["level"] == "likely"] == ["KWR-2026-0001"]
