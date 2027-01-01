"""knownwrong: does your code use a function that is known to return wrong results in the version you have?"""
from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
import sys
import textwrap
from pathlib import Path

from . import __version__, describe, measure, model, osv, report, scan

SITE = "https://alpalbayrak91-boop.github.io/knownwrong"


def database(explicit: str | None) -> Path:
    for p in (explicit, os.environ.get("KNOWNWRONG_DB")):
        if p:
            return Path(p)
    packaged = Path(__file__).with_name("advisories")
    return packaged if packaged.is_dir() else Path(__file__).resolve().parents[2] / "advisories"


def _wrap(label: str, text: str) -> str:
    return textwrap.fill(text, 100, initial_indent=f"      {label:<10}", subsequent_indent=" " * 16)


def fixed_in(a: model.Advisory) -> str:
    text = {"value": "in {}", "error": "in {}, which raises an error instead", "": "upstream, not yet in a release"}[a.fix]
    return text.format(f"{a.package} {(a.measured or {}).get('first_fixed')}")


def _require_uv() -> bool:
    if shutil.which("uv"):
        return True
    print("This command requires uv (https://docs.astral.sh/uv/). Install uv and try again.", file=sys.stderr)
    return False


def cmd_check(args: argparse.Namespace) -> int:
    paths = [Path(p) for p in args.paths or ["."]]
    if args.lock:
        versions, source = scan.versions_from_file(Path(args.lock)), args.lock
    elif args.python:
        versions, source = scan.versions_from_python(args.python), args.python
    else:
        versions, source = scan.find_versions(paths[0] if paths[0].is_dir() else paths[0].parent)
    if not versions:
        print("No versions found. Pass --lock FILE or --python INTERPRETER.", file=sys.stderr)
        return 2
    all_advisories = model.load_all(database(args.db))
    has_verified = any(a.verified and not a.withdrawn for a in all_advisories)
    advisories = all_advisories if (args.unverified or not has_verified) else [a for a in all_advisories if a.verified]
    findings, unreadable = scan.scan(advisories, versions, paths)
    unverified_hits = 0
    if has_verified and not args.unverified:
        extra, _ = scan.scan([a for a in all_advisories if not a.verified], versions, paths)
        unverified_hits = sum(f.level in ("likely", "called") for f in extra)
    if args.json:
        print(json.dumps({"versions_from": source, "findings": [{
            "id": f.advisory.id, "package": f.advisory.package, "version": f.version, "level": f.level,
            "verified": f.advisory.verified, "heading": describe.code_heading(f.advisory),
            "rule": describe.code_applies(f.advisory), "workaround_code": describe.code_workaround(f.advisory),
            "witness": describe.code_witness(f.advisory),
            "title": f.advisory.title, "condition": f.advisory.condition, "workaround": f.advisory.workaround,
            "first_fixed": f.advisory.measured["first_fixed"], "url": f"{SITE}/{f.advisory.id}",
            "calls": [{"file": c.file, "line": c.line, "code": c.text} for c in f.calls]} for f in findings]}, indent=1))
    else:
        shown = [f for f in findings
                 if f.level in ("likely", "called") or args.all or (f.level == "maybe" and args.maybe)]
        for f in shown:
            a = f.advisory
            likely = "  LIKELY" if f.level == "likely" else ""
            tier = "  [UNVERIFIED]" if (has_verified and not a.verified) else ""
            print(f"\n{a.id}  {a.package} {f.version}{likely}{tier}\n  {describe.code_heading(a)}")
            for c in f.calls[:3]:
                print(f"      {c.file}:{c.line}: {c.text}")
            if len(f.calls) > 3:
                print(f"      ... and {len(f.calls) - 3} more calls")
            for label, value in describe.finding_fields(a, fixed_in(a)):
                print(_wrap(label, value))
        n = {k: sum(f.level == k for f in findings) for k in scan.ORDER}
        known = sorted({a.package for a in all_advisories} & set(versions))
        print(f"\nVersions from {source}. Covered packages in use: {', '.join(known) or 'none'}.")
        extra_note = f", {unverified_hits} in unverified entries (--unverified)" if unverified_hits else ""
        print(f"{n['likely'] + n['called']} known wrong results in functions you call, {n['likely']} of them under "
              f"common conditions.\n{n['maybe']} more in methods that share a name with one you call (--maybe), "
              f"{n['installed']} in functions you do not seem to use (--all){extra_note}.")
        print("No finding does not mean that a result is right. It means that this database knows nothing about it.")
    for u in unreadable:
        print(f"could not parse {u}", file=sys.stderr)
    return 1 if any(f.level == "likely" for f in findings) else 0


def cmd_show(args: argparse.Namespace) -> int:
    a = next((x for x in model.load_all(database(args.db)) if x.id == args.id.upper()), None)
    if not a:
        print(f"unknown advisory {args.id}", file=sys.stderr)
        return 2
    m = a.measured or {}
    tier = "verified core" if a.verified else "unverified"
    print(f"{a.id}  {a.package}  ({tier})\n{a.title}\n")
    if a.withdrawn:
        print(_wrap("WITHDRAWN", a.withdrawn_reason) + "\n")
    for k, v in (("when", a.condition), ("but", a.right_by_chance), ("untested", a.limits), ("effect", a.consequence),
                 ("until", a.workaround), ("rule", describe.code_applies(a)), ("code-fix", describe.code_workaround(a)),
                 ("affected", f"{m.get('first_affected')} to {m.get('last_affected')}, "
                              f"measured on {len(m.get('releases', {}))} releases"),
                 ("fixed", fixed_in(a)), ("report", a.issue)):
        if v:
            print(_wrap(k, v))
    print(f"\n  Evidence on {a.package} {m.get('example_release', m.get('last_affected'))}:")
    for c in m.get("example", []):
        print(f"      {'WRONG' if c['outcome'] == 'wrong' else c['outcome']:<8}{c['name']}: returned {c['observed']}"
              + (f", correct is {c['expected']}" if c["outcome"] == "wrong" else ""))
    return 0


def cmd_run(args: argparse.Namespace) -> int:
    """Re-run the evidence yourself in a throwaway environment."""
    if not _require_uv():
        return 2
    a = next((x for x in model.load_all(database(args.db)) if x.id == args.id.upper()), None)
    if not a:
        print(f"unknown advisory {args.id}", file=sys.stderr)
        return 2
    want = args.version or (a.measured or {}).get("last_affected")
    rel = next((r for r in measure.releases(a.package) if r.version == want), None)
    if not rel:
        print(f"{a.package} {want} cannot be installed from a wheel here", file=sys.stderr)
        return 2
    res = measure.measure(a.package, [a], [rel])[a.id][rel.version]
    print(json.dumps(res, indent=1))
    return 0


def cmd_validate(args: argparse.Namespace) -> int:
    advisories = model.load_all(database(args.db))
    bad = [(a.id, p) for a in advisories for p in model.validate(a) + scan.example_problems(a)]
    ids = [a.id for a in advisories]
    bad += [(i, "duplicate id") for i in {i for i in ids if ids.count(i) > 1}]
    for i, p in bad:
        print(f"{i}: {p}")
    print(f"{len(advisories)} advisories, {len(bad)} problems")
    return 1 if bad else 0


def cmd_stats(args: argparse.Namespace) -> int:
    """Counts about this database. If a number about knownwrong is stated anywhere, this command must reproduce it."""
    db = database(args.db)
    d = report.stats(model.load_all(db))
    d["audits"], d["audits_overlap"] = report.audits(db.parent / "audits")
    if args.json:
        print(json.dumps(d, indent=1))
        return 0
    print(f"{d['advisories']} advisories in {len(d['by_package'])} packages: "
          + ", ".join(f"{p} {n}" for p, n in d["by_package"].items()))
    if d["verified"]:
        print(f"{d['verified']} verified core advisories in {len(d['verified_by_package'])} packages: "
              + ", ".join(f"{p} {n}" for p, n in d["verified_by_package"].items())
              + f" ({d['unverified']} unverified)")
    print(f"{d['measured']} measured, on {d['releases_tested']} package releases ({d['evidence_runs']} evidence runs "
          "that gave an answer)")
    print("\nOpen points, in number of advisories:")
    for text, n in d["open_points"].items():
        print(f"  {n:>4}  {text}")
    if d["audits"]:
        print("\nAudits of random samples (see audits/README.md):")
        for name, c in d["audits"].items():
            print(f"  {name}: {sum(c.values())} entries, " + ", ".join(f"{n} {v}" for v, n in c.items()))
        o = d["audits_overlap"]
        print(f"  {o['entries']} entries were in more than one sample; the verdict was the same for {o['same_verdict']}")
    return 0


def cmd_sample(args: argparse.Namespace) -> int:
    """An empty review sheet for a random sample, as CSV. See docs/human-audit.md."""
    out = csv.writer(sys.stdout, lineterminator="\n")
    out.writerow(("id", "package", "evidence", "upstream_report", "verdict", "problems", "minutes"))
    for a in report.sample(model.load_all(database(args.db)), args.n, args.seed, include_unverified=args.unverified):
        out.writerow((a.id, a.package, f"{SITE}/{a.id}", a.issue, "", "", ""))
    return 0


def cmd_measure(args: argparse.Namespace) -> int:
    if not _require_uv():
        return 2
    todo = [a for a in model.load_all(database(args.db)) if a.package == args.package and (not args.ids or a.id in args.ids)]
    rels = measure.releases(args.package)
    if args.versions:
        rels = [r for r in rels if r.version in args.versions]
    if args.shard:
        i, n = map(int, args.shard.split("/"))
        rels = measure.shard(rels, i, n)
    result = measure.measure(args.package, todo, rels)
    Path(args.out).write_text(json.dumps(result))
    return 0


def cmd_test_rules(args: argparse.Namespace) -> int:
    """Test the documented condition, the workaround and the example of each advisory. Writes tested.json next to them."""
    if not _require_uv():
        return 2
    todo = [a for a in model.load_all(database(args.db)) if (not args.package or a.package == args.package)
            and (not args.ids or a.id in args.ids)]
    if args.sampler and len(todo) != 1:
        print("--sampler needs exactly one --ids", file=sys.stderr)
        return 2
    blind_path = Path(args.blind) if args.blind else None
    if blind_path and blind_path.is_file() and len(todo) != 1:
        print("--blind FILE needs exactly one --ids (or pass a directory of <ID>.py files)", file=sys.stderr)
        return 2
    bad = 0
    for a in todo if args.ids else ():
        if not (a.path / "rule.py").exists() or not a.measured:
            print(f"{a.id}: nothing tested, {'measured.json' if (a.path / 'rule.py').exists() else 'rule.py'} is missing")
            bad += 1
    for package in sorted({a.package for a in todo}):
        group = [a for a in todo if a.package == package]
        runs = measure.test_rules(package, group, args.n, args.seed, args.sampler and Path(args.sampler), blind_path)
        for aid, res in runs.items():
            a = next(x for x in group if x.id == aid)
            if not args.sampler and not args.blind:
                (a.path / "tested.json").write_text(json.dumps({**res, "run": args.run_url}, indent=1) + "\n")
            problems = (model.validate(a) + scan.example_problems(a)
                        + model.rule_problems(res, bool(a.right_by_chance)) + model.blind_problems(res))
            for p in problems:
                bad += 1
                print(f"{aid}: {p}")
            for r in res.values() if (args.ids or args.blind) and problems else ():
                for x in r["rule"].get("unexpected", ())[:6]:
                    what = "workaround()" if x.get("workaround") else f"applies() is {x['applies']}, observed()"
                    print(f"    {r['version']}: payload {x['payload']}\n        {what} gave {x['observed']}, correct is "
                          f"{x.get('expected')}: {x['outcome']}" + (f", warned {x['warnings']}" if x.get("warnings") else ""))
                for x in r["rule"].get("blind", {}).get("mismatches", ())[:6]:
                    if x.get("blind_workaround"):
                        print(f"    {r['version']}: payload {x['payload']}\n        blind workaround() gave {x['observed']}, "
                              f"correct is {x.get('expected')}: {x['outcome']}")
                    else:
                        print(f"    {r['version']}: payload {x['payload']}\n        rule.applies={x['rule_applies']} vs "
                              f"blind.applies={x['blind_applies']} (package outcome: {x['outcome']})")
            for r in res.values() if args.ids else ():
                print(f"    {r['version']}: {json.dumps({k: v for k, v in r['rule'].items() if k != 'unexpected'})}")
                if "example" in r:
                    print("        example.py prints: " + r["example"]["output"].strip().replace("\n", "\n        "))
    print(f"{len(todo)} advisories, {bad} problems")
    return 1 if bad else 0


def cmd_probe(args: argparse.Namespace) -> int:
    """Compare neighbouring calls on the last affected and the first fixed release."""
    if not _require_uv():
        return 2
    a = next((x for x in model.load_all(database(args.db)) if x.id == args.id.upper()), None)
    if not a:
        print(f"unknown advisory {args.id}", file=sys.stderr)
        return 2
    runs = measure.probe(a, Path(args.variants))
    for v, r in runs:
        if r.get("error"):
            print(f"{a.package} {v}: {r['error']}")
    old = {x["label"]: x for x in runs[0][1]["variants"]}
    new = {x["label"]: x for x in runs[1][1]["variants"]} if len(runs) > 1 else {}
    for label, x in old.items():
        y = new.get(label)
        mark = "" if not y else "same       " if x["result"] == y["result"] else "DIFFERENT  "
        print(f"{mark}{label}\n    {runs[0][0]}: {x['result'][:300]}" + (f"  (warns: {x['warnings']})" if x["warnings"] else "")
              + (f"\n    {runs[1][0]}: {y['result'][:300]}" if y and mark.startswith("DIFF") else ""))
    return 0


def cmd_plan(args: argparse.Namespace) -> int:
    """Split the work into jobs for a build matrix (at most 256)."""
    todo = sorted({a.package for a in model.load_all(database(args.db))} & set(args.packages or ()) or
                  {a.package for a in model.load_all(database(args.db))})
    sizes = {p: len(measure.releases(p)) for p in todo}
    per_job = max(args.per_job, -(-sum(sizes.values()) // 200))
    print(json.dumps([{"package": p, "shard": f"{i}/{n}"} for p, size in sizes.items()
                      for n in [-(-size // per_job)] for i in range(n)]))
    return 0


def cmd_merge(args: argparse.Namespace) -> int:
    parts = [json.loads(Path(p).read_text()) for p in args.parts]
    problems = measure.merge(parts, model.load_all(database(args.db)), args.run_url)
    print("\n".join(problems) or "all measurements agree with the advisories")
    return 1 if problems else 0


def cmd_export(args: argparse.Namespace) -> int:
    """records.json: all advisories as OSV. index.json: package -> affected version -> ids, for the endpoint."""
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    advisories = [a for a in model.load_all(database(args.db)) if a.affected_versions()]
    has_verified = any(a.verified and not a.withdrawn for a in advisories)
    index: dict[str, dict[str, list[str]]] = {}
    for a in advisories:                              # withdrawn/unverified entries stay readable by id
        if a.withdrawn or (has_verified and not args.unverified and not a.verified):
            continue
        for v in a.measured["releases"]:              # includes releases between two affected ones that no longer install
            if a.affects(v):
                index.setdefault(scan.normalise(a.package), {}).setdefault(v, []).append(a.id)
    (out / "records.json").write_text(json.dumps([osv.to_osv(a, SITE) for a in advisories]) + "\n")
    (out / "index.json").write_text(json.dumps(index) + "\n")
    print(f"{len(advisories)} OSV records in {out}")
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="knownwrong", description=__doc__)
    p.add_argument("--version", action="version", version=__version__)
    p.add_argument("--db", help="advisory directory (default: the one shipped with this version)")
    sub = p.add_subparsers(dest="command", required=True)
    c = sub.add_parser("check", help="check your code and your pinned versions")
    c.add_argument("paths", nargs="*", help="project directory, files or notebooks (default: .)")
    c.add_argument("--lock", help="lock or requirements file")
    c.add_argument("--python", help="take versions from this interpreter's environment")
    c.add_argument("--maybe", action="store_true", help="also show calls to methods that only share the name")
    c.add_argument("--all", action="store_true", help="also show advisories for functions you do not seem to call")
    c.add_argument("--unverified", action="store_true", help="also include entries outside the verified core")
    c.add_argument("--json", action="store_true")
    c.set_defaults(func=cmd_check)
    s = sub.add_parser("show", help="show one advisory with its evidence")
    s.add_argument("id")
    s.set_defaults(func=cmd_show)
    r = sub.add_parser("run", help="re-run the evidence in a throwaway environment (needs uv)")
    r.add_argument("id")
    r.add_argument("--version", help="release to test (default: the last affected one)")
    r.set_defaults(func=cmd_run)
    v = sub.add_parser("validate", help="check the advisory files")
    v.set_defaults(func=cmd_validate)
    t = sub.add_parser("stats", help="counts about this database: entries, releases tested, open points, audits")
    t.add_argument("--json", action="store_true")
    t.set_defaults(func=cmd_stats)
    a = sub.add_parser("sample", help="draw a random sample as an empty review sheet (CSV)")
    a.add_argument("n", type=int)
    a.add_argument("--seed", type=int, required=True)
    a.add_argument("--unverified", action="store_true", help="sample from all live entries, including unverified ones")
    a.set_defaults(func=cmd_sample)
    m = sub.add_parser("measure", help="run the evidence on many releases (needs uv)")
    m.add_argument("package")
    m.add_argument("--versions", nargs="*")
    m.add_argument("--ids", nargs="*")
    m.add_argument("--shard", help="i/n")
    m.add_argument("--out", default="part.json")
    m.set_defaults(func=cmd_measure)
    u = sub.add_parser("test-rules", help="test documented conditions and workarounds on random inputs (needs uv)")
    u.add_argument("package", nargs="?")
    u.add_argument("--ids", nargs="*")
    u.add_argument("-n", type=int, default=400, help="random inputs per advisory and release")
    u.add_argument("--seed", type=int, default=1)
    u.add_argument("--sampler", help="file with another sample(rng), to attack the condition of one entry; nothing is recorded")
    u.add_argument("--blind", help="file or directory of blind applies()/workaround() written from text alone; nothing is recorded")
    u.add_argument("--run-url", default="")
    u.set_defaults(func=cmd_test_rules)
    b = sub.add_parser("probe", help="compare neighbouring calls on the affected and the fixed release (needs uv)")
    b.add_argument("id")
    b.add_argument("variants", help="file with variants() -> [(label, function without arguments), ...]")
    b.set_defaults(func=cmd_probe)
    n = sub.add_parser("plan", help="print the build matrix for measuring everything")
    n.add_argument("packages", nargs="*")
    n.add_argument("--per-job", type=int, default=8)
    n.set_defaults(func=cmd_plan)
    g = sub.add_parser("merge", help="combine measurements into the advisories")
    g.add_argument("parts", nargs="+")
    g.add_argument("--run-url", default="")
    g.set_defaults(func=cmd_merge)
    e = sub.add_parser("export", help="write OSV records and the index for the endpoint")
    e.add_argument("out")
    e.add_argument("--unverified", action="store_true", help="also index entries outside the verified core")
    e.set_defaults(func=cmd_export)
    args = p.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
