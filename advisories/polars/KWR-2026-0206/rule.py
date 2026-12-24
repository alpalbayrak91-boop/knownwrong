import datetime
import random


def _decode_vals(z, dtype):
    if dtype == "Date":
        base = datetime.date(2024, 1, 1)
        return [None if v is None else base + datetime.timedelta(days=int(v) + 20) for v in z]
    return z


def _pre_sorted_rows(s, vals, pre_sort, nulls_last):
    rows = list(zip(s, vals))
    if pre_sort is None:
        return rows
    non_null = [r for r in rows if r[1] is not None]
    nulls = [r for r in rows if r[1] is None]
    non_null.sort(key=lambda r: r[1], reverse=(pre_sort == "desc"))
    return non_null + nulls if nulls_last else nulls + non_null


def _maintained_agg(rows, agg):
    groups = {}
    for k, v in rows:
        groups.setdefault(k, []).append(v)
    out = []
    for vals in groups.values():
        nn = [v for v in vals if v is not None]
        out.append((max(nn) if agg == "max" else min(nn)) if nn else None)
    return out


def sample(rng: random.Random):
    dtype = rng.choice(["Int64", "Float64", "String", "Date", "Boolean"])
    n_groups = 2 if dtype == "Boolean" else rng.choice([2, 3])
    names = ["a", "b", "c"][:n_groups]

    if dtype == "Boolean":
        n_rows = rng.randint(3, 5)
        s = [rng.choice(names) for _ in range(n_rows)]
        s[0], s[1] = "a", "b"
        z = [rng.choice([False, True]) for _ in range(n_rows)]
    else:
        base_vals = [rng.randint(-10, 40) for _ in range(rng.randint(3, 6))]
        while len(set(base_vals)) < n_groups:
            base_vals.append(rng.randint(-10, 40))

        def fmt(v):
            if dtype == "Float64":
                return float(v)
            if dtype == "String":
                return f"k{v + 100:03d}"
            return v

        s = [rng.choice(names) for _ in base_vals]
        for i, nm in enumerate(names):
            s[i] = nm
        z = [fmt(v) for v in base_vals]

    if rng.random() < 0.75:
        s.append(rng.choice(names + ["d"]) if rng.random() < 0.25 else rng.choice(names))
        z.append(None)

    return {
        "s": s,
        "z": z,
        "pre_sort": rng.choice(["asc", "desc", "asc", "desc", None]),
        "pre_nulls_last": rng.choice([True, False]),
        "agg": rng.choice(["max", "min"]),
        "post_desc": rng.choice([True, False]),
        "post_nulls_last": rng.choice([True, False]),
        "mo": rng.choice([True, True, True, False]),
        "target": rng.choice(["df", "series"]),
        "dtype": dtype,
    }


def applies(p):
    if not p["mo"] or p["pre_sort"] is None or None not in p["z"]:
        return False
    vals = _decode_vals(p["z"], p["dtype"])
    rows = _pre_sorted_rows(p["s"], vals, p["pre_sort"], p["pre_nulls_last"])
    agg_vals = _maintained_agg(rows, p["agg"])
    nn = [v for v in agg_vals if v is not None]
    if len(nn) < 2:
        return False
    want_nn = sorted(nn, reverse=p["post_desc"])
    same_dir = (p["pre_sort"] == "desc") == p["post_desc"]
    got_nn = nn if same_dir else list(reversed(nn))
    return got_nn != want_nn


def workaround(p):
    import polars as pl

    dtype_map = {
        "Int64": pl.Int64,
        "Float64": pl.Float64,
        "String": pl.String,
        "Date": pl.Date,
        "Boolean": pl.Boolean,
    }
    vals = _decode_vals(p["z"], p["dtype"])
    df = pl.DataFrame({
        "s": p["s"],
        "z": pl.Series(vals, dtype=dtype_map[p["dtype"]]),
    })
    if p["pre_sort"] is not None:
        df = df.sort("z", descending=p["pre_sort"] == "desc", nulls_last=p["pre_nulls_last"])
    grouped = df.group_by("s", maintain_order=p["mo"]).agg(
        getattr(pl.col("z"), p["agg"])().alias("v")
    )
    rebuilt = pl.DataFrame(grouped.to_dict(as_series=False))
    if p["target"] == "series":
        out = rebuilt["v"].sort(descending=p["post_desc"], nulls_last=p["post_nulls_last"]).to_list()
    else:
        out = rebuilt.sort("v", descending=p["post_desc"], nulls_last=p["post_nulls_last"])["v"].to_list()
    if p["dtype"] == "Date":
        return [None if d is None else d.isoformat() for d in out]
    return out
