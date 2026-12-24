import json
import random


def sample(rng: random.Random):
    op = rng.choice(["write_ndjson", "write_json"])
    direct = rng.random() < 0.25
    n = rng.choice([0, 1, 2, 3, 4, 5, 7])
    kind = rng.choice(["int", "int_dup", "str", "empty_mix"])

    rows = []
    for _ in range(n):
        if kind == "empty_mix":
            ln = rng.choice([0, 0, 1, 2, 3])
            rows.append([rng.choice([-5, 0, 1, 2, 99]) for _ in range(ln)])
        elif kind == "int_dup":
            ln = rng.choice([1, 2])
            v = rng.choice([1, 2])
            rows.append([v] * ln)
        elif kind == "str":
            ln = rng.choice([0, 1, 2, 3])
            rows.append([rng.choice(["a", "b", "c", "", "x\ny", "tr-ş"]) for _ in range(ln)])
        else:
            ln = rng.choice([0, 1, 2, 3, 4])
            rows.append([rng.choice([-100, -1, 0, 1, 2, 3, 10, 1000]) for _ in range(ln)])

    mode = rng.choice(["random", "none", "all", "first", "middle", "last", "multi"])
    if n == 0 or mode == "none":
        mask = [False] * n
    elif mode == "all":
        mask = [True] * n
    elif mode == "first":
        mask = [True] + [False] * (n - 1)
    elif mode == "last":
        mask = [False] * (n - 1) + [True]
    elif mode == "middle" and n >= 3:
        mask = [False] * n
        mask[rng.randint(1, n - 2)] = True
    elif mode == "multi":
        mask = [rng.random() < 0.5 for _ in range(n)]
    else:
        mask = [rng.random() < 0.35 for _ in range(n)]

    return {"op": op, "rows": rows, "mask": mask, "direct": direct}


def applies(p):
    if p["direct"]:
        return False
    seen_masked_nonempty = False
    for r, m in zip(p["rows"], p["mask"]):
        if m and len(r) > 0:
            seen_masked_nonempty = True
        elif not m and len(r) > 0 and seen_masked_nonempty:
            return True
    return False


def workaround(p):
    import polars as pl

    if p["direct"]:
        vals = [None if m else r for r, m in zip(p["rows"], p["mask"])]
        if len(vals) == 0:
            out = pl.DataFrame({"id": pl.Series([], dtype=pl.Int64), "v": pl.Series([], dtype=pl.List(pl.Int64))})
        else:
            out = pl.DataFrame({"id": list(range(len(vals))), "v": vals})
    else:
        if len(p["rows"]) == 0:
            df = pl.DataFrame({"id": pl.Series([], dtype=pl.Int64), "v": pl.Series([], dtype=pl.List(pl.Int64))})
        else:
            df = pl.DataFrame({"id": list(range(len(p["rows"]))), "v": p["rows"]})
        mask = pl.Series(p["mask"], dtype=pl.Boolean)
        out = df.with_columns(pl.when(mask).then(None).otherwise(pl.col("v")).alias("v"))
    out = out.with_columns(pl.col("v").list.eval(pl.element()))
    if p["op"] == "write_json":
        return [row["v"] for row in json.loads(out.write_json())]
    text = out.write_ndjson()
    if not text.strip():
        return []
    return [json.loads(line)["v"] for line in text.strip().split("\n")]
