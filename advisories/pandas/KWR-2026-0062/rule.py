"""Condition and workaround for KWR-2026-0062."""


def sample(rng):
    ncols = rng.choice([2, 3, 4])
    nrows = rng.choice([2, 3, 4, 11, 12])
    header_tabs = rng.choice([0, 0, 0, 1])
    sep = rng.choice([None, None, "\t"])
    crlf = rng.choice([False, False, True])
    eol = "\r\n" if crlf else "\n"

    words = ["alpha", "beta", "gamma", "delta", "red", "blue", "green", "north", "south", "east"]
    header = ("\t" * header_tabs) + "\t".join(f"c{i}" for i in range(ncols))

    empty_mode = rng.choice(["none", "early_first", "early_space_tab", "late_first", "second_col"])
    rows = []
    for r in range(nrows):
        idx_prefix = f"k{r}\t" if header_tabs == 1 else ""
        cells = [rng.choice(words) for _ in range(ncols)]
        if header_tabs == 0:
            if empty_mode == "early_first" and r == min(1, nrows - 1):
                cells[0] = ""
            elif empty_mode == "early_space_tab" and r == min(1, nrows - 1):
                cells[0] = " "
            elif empty_mode == "late_first" and r == nrows - 1 and nrows >= 11:
                cells[0] = ""
            elif empty_mode == "second_col" and r == 0:
                cells[1] = ""
        else:
            if empty_mode == "early_first" and r == min(1, nrows - 1):
                cells[0] = ""
        rows.append(idx_prefix + "\t".join(cells))

    text = eol.join([header] + rows) + eol
    return {"text": text, "sep": sep}


def applies(p):
    lines = p["text"][:10000].split("\n")[:-1][:10]
    if len(lines) <= 1:
        return False
    new_counts = {x.lstrip(" ").count("\t") for x in lines}
    if len(new_counts) != 1 or next(iter(new_counts)) == 0:
        return False
    index_length = len(lines[0]) - len(lines[0].lstrip(" \t"))
    if index_length != 0:
        if p["sep"] is not None:
            return True
        data_lines = p["text"].splitlines()[1:]
        return any(
            any(c == "" or " " in c for c in line.split("\t"))
            for line in data_lines
        )
    if p["sep"] is not None:
        return False
    old_counts = {x.lstrip().count("\t") for x in lines}
    return len(old_counts) != 1 or next(iter(old_counts)) == 0


def workaround(p):
    import pandas as pd
    from unittest.mock import patch

    lines = p["text"][:10000].split("\n")[:-1][:10]
    kwargs = {"sep": "\t"}
    if lines:
        index_length = len(lines[0]) - len(lines[0].lstrip(" \t"))
        if index_length != 0:
            kwargs["index_col"] = list(range(index_length))
    with patch("pandas.io.clipboard.clipboard_get", return_value=p["text"]):
        df = pd.read_clipboard(**kwargs)
    return {
        "columns": [str(c) for c in df.columns.tolist()],
        "index": [str(x) for x in df.index.tolist()],
        "values": [
            [None if pd.isna(value) else str(value) for value in row]
            for row in df.values.tolist()
        ],
    }
