import json
import random


def sample(rng: random.Random):
    n = rng.randint(2, 5)
    kind = rng.choice(["int", "str"])
    rows = []
    for _ in range(n):
        length = rng.choice([0, 1, 2, 3])
        if kind == "int":
            rows.append([rng.randint(1, 50) for _ in range(length)])
        else:
            rows.append([rng.choice(["a", "b", "c", "d", "e", "f", "g", "h"]) for _ in range(length)])
    mask = [rng.random() < 0.4 for _ in range(n)]
    return {
        "op": rng.choice(["write_ndjson", "write_json"]),
        "rows": rows,
        "mask": mask,
        "direct": rng.random() < 0.25,
    }


def applies(p):
    if p["direct"]:
        return False
    seen_masked_nonempty = False
    for r, m in zip(p["rows"], p["mask"]):
        if m and len(r) > 0:
            seen_masked_nonempty = True
        elif not m and seen_masked_nonempty and len(r) > 0:
            return True
    return False


def workaround(p):
    import polars as pl

    if p["direct"]:
        vals = [None if m else r for r, m in zip(p["rows"], p["mask"])]
        out = pl.DataFrame({"id": list(range(len(vals))), "v": vals})
    else:
        df = pl.DataFrame({"id": list(range(len(p["rows"]))), "v": p["rows"]})
        mask = pl.Series(p["mask"])
        out = df.with_columns(pl.when(mask).then(None).otherwise(pl.col("v")).alias("v"))
    out = out.with_columns(pl.col("v").list.eval(pl.element()))
    if p["op"] == "write_json":
        return [row["v"] for row in json.loads(out.write_json())]
    text = out.write_ndjson()
    return [json.loads(line)["v"] for line in text.strip().split("\n")]
