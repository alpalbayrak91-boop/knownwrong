"""Condition and workaround rule for KWR-2026-0327."""


def _csv_bytes(p):
    sep = p["sep"]
    header = f"Name{sep}Address{sep}Email{sep}Number\n"
    pad_str = "x" * p["pad"]
    ending = "\nEND" if p["multiline"] else " END"
    lines = [header]
    if p["multiline"] and p["newline_first"]:
        for i in range(p["rows"]):
            t = f"{i:06d}"
            lines.append(f'"N{t}"{sep}"A{t}:{ending}{pad_str}"{sep}"u{t}@e.com"{sep}"{t}"\n')
    else:
        for i in range(p["rows"]):
            t = f"{i:06d}"
            lines.append(f'"N{t}"{sep}"A{t}:{pad_str}{ending}"{sep}"u{t}@e.com"{sep}"{t}"\n')
    return "".join(lines).encode("utf-8")


def sample(rng):
    rows = rng.choice([50, 250, 1024, 1025, 1500, 2003, 2500])
    pad = rng.choice([64, 256, 512, 1024, 2048])
    return {
        "rows": rows,
        "pad": pad,
        "sep": rng.choice([",", ";", "\t", "|"]),
        "multiline": rng.choice([True, True, False]),
        "newline_first": rng.choice([False, False, True]),
        "ignore_errors": rng.choice([False, True]),
        "low_memory": rng.choice([False, True]),
        "n_threads": rng.choice([1, 2, 4]),
    }


def applies(p):
    return (
        p["rows"] > 1024
        and p["n_threads"] > 1
        and p["multiline"]
    )


def workaround(p):
    import polars as pl

    df = pl.read_csv(
        _csv_bytes(p),
        separator=p["sep"],
        ignore_errors=p["ignore_errors"],
        low_memory=p["low_memory"],
        n_threads=1,
        schema_overrides={
            "Name": pl.Utf8,
            "Address": pl.Utf8,
            "Email": pl.Utf8,
            "Number": pl.Int64,
        },
    )
    return int(df.height)
