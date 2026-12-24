"""Parallel read_csv and scan_csv split records at newlines inside quoted fields."""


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


def cases():
    return [
        ("2003 rows, comma separator, default ignore_errors=False, n_threads=2", True,
         {"rows": 2003, "pad": 1024, "sep": ",", "multiline": True, "newline_first": False,
          "ignore_errors": False, "low_memory": False, "n_threads": 2}),
        ("2003 rows, semicolon separator, ignore_errors=True, low_memory=True, n_threads=4", True,
         {"rows": 2003, "pad": 1024, "sep": ";", "multiline": True, "newline_first": False,
          "ignore_errors": True, "low_memory": True, "n_threads": 4}),
        ("2003 rows, larger 2 KB quoted first lines, n_threads=2", True,
         {"rows": 2003, "pad": 2048, "sep": ";", "multiline": True, "newline_first": False,
          "ignore_errors": True, "low_memory": False, "n_threads": 2}),
        ("1500 rows, quoted newline precedes long padding, n_threads=2", True,
         {"rows": 1500, "pad": 512, "sep": ",", "multiline": True, "newline_first": True,
          "ignore_errors": False, "low_memory": False, "n_threads": 2}),
        ("same multi-chunk CSV with n_threads=1", False,
         {"rows": 2003, "pad": 1024, "sep": ",", "multiline": True, "newline_first": False,
          "ignore_errors": False, "low_memory": False, "n_threads": 1}),
        ("same large file without embedded newlines", False,
         {"rows": 2003, "pad": 1024, "sep": ",", "multiline": False, "newline_first": False,
          "ignore_errors": False, "low_memory": False, "n_threads": 2}),
        ("quoted newlines in a 1024-row file (single chunk)", False,
         {"rows": 1024, "pad": 1024, "sep": ",", "multiline": True, "newline_first": False,
          "ignore_errors": False, "low_memory": False, "n_threads": 2}),
        ("quoted newlines in a small file (50 rows)", False,
         {"rows": 50, "pad": 1024, "sep": ",", "multiline": True, "newline_first": False,
          "ignore_errors": False, "low_memory": False, "n_threads": 2}),
    ]


def observed(p):
    import polars as pl

    df = pl.read_csv(
        _csv_bytes(p),
        separator=p["sep"],
        ignore_errors=p["ignore_errors"],
        low_memory=p["low_memory"],
        n_threads=p["n_threads"],
        schema_overrides={
            "Name": pl.Utf8,
            "Address": pl.Utf8,
            "Email": pl.Utf8,
            "Number": pl.Int64,
        },
    )
    return int(df.height)


def expected(p):
    return int(p["rows"])
