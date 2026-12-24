import random


def sample(rng: random.Random):
    dtype = rng.choice(["Float64", "Float32", "Float64", "Int64"])
    n_rows = rng.choice([1, 2, 3, 4])
    n_cols = rng.choice([1, 2])
    cols = {}
    for c in range(n_cols):
        name = chr(ord("a") + c)
        if dtype == "Int64":
            vals = [rng.choice([1, 2, 5, 10, None]) for _ in range(n_rows)]
        else:
            vals = [rng.choice([0.25, 0.5, 1.5, 2.5, 3.5, 10.0, 20.0, None]) for _ in range(n_rows)]
        cols[name] = vals
    return {
        "op": rng.choice(["write_csv", "sink_csv"]),
        "dtype": dtype,
        "cols": cols,
        "sci": rng.choice([True, True, False]),
        "comma": rng.choice([True, True, False]),
        "prec": rng.choice([None, None, None, 2]),
        "sep": rng.choice([";", "\t", "|"]),
    }


def applies(p):
    if p["dtype"] not in ("Float64", "Float32"):
        return False
    if not (p["sci"] and p["comma"] and p["prec"] is None):
        return False
    return any(sum(1 for v in col if v is not None) >= 2 for col in p["cols"].values())


def workaround(p):
    import io
    import polars as pl

    dtype = getattr(pl, p["dtype"])
    df = pl.DataFrame({k: pl.Series(v, dtype=dtype) for k, v in p["cols"].items()})
    kwargs = dict(
        float_scientific=p["sci"],
        decimal_comma=False,
        float_precision=p["prec"],
        separator=p["sep"],
    )
    if p["op"] == "sink_csv":
        buf = io.BytesIO()
        df.lazy().sink_csv(buf, **kwargs)
        text = buf.getvalue().decode()
    else:
        text = df.write_csv(**kwargs)
    if p["comma"] and p["dtype"] in ("Float64", "Float32"):
        header, _, body = text.partition("\n")
        return header + "\n" + body.replace(".", ",")
    return text
