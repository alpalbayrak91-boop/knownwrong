"""How did the measured verdicts change between two commits of this repository?

    python tools/compare_measurements.py 6263ed1b 0142eb91
"""
import json
import subprocess
import sys

RANGE = ("first_affected", "last_affected", "first_fixed")


def git(*args: str) -> str:
    return subprocess.run(["git", *args], capture_output=True, text=True, check=True).stdout


def measured(commit: str) -> dict[str, dict]:
    files = git("ls-tree", "-r", "--name-only", commit, "advisories").split()
    return {f.split("/")[2]: json.loads(git("show", f"{commit}:{f}")) for f in files if f.endswith("measured.json")}


def main(old_commit: str, new_commit: str) -> None:
    old, new = measured(old_commit), measured(new_commit)
    both = sorted(old.keys() & new.keys())
    compared, changed = 0, {}
    for i in both:
        a, b = old[i]["releases"], new[i]["releases"]
        pairs = [(a[v]["verdict"], b[v]["verdict"]) for v in a.keys() & b.keys()]
        pairs = [p for p in pairs if "noenv" not in p]           # the release could not be installed
        compared += len(pairs)
        if n := sum(x != y for x, y in pairs):
            changed[i] = n
    ranges = [i for i in both if any(old[i][k] != new[i][k] for k in RANGE)]
    print(f"{sum(changed.values())} of {compared} verdicts changed, in {len(changed)} of {len(both)} entries")
    print(f"the affected range changed in {len(ranges)} entries:")
    for i in ranges:
        print(f"  {i}  " + "  ->  ".join(f"{m['first_affected']} to {m['last_affected']}, fixed in {m['first_fixed']}"
                                         for m in (old[i], new[i])))


if __name__ == "__main__":
    main(*sys.argv[1:3])
