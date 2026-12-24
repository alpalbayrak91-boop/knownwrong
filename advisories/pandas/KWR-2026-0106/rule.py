"""Condition and workaround for KWR-2026-0106."""


def sample(rng):
    func = rng.choice(["read_csv", "read_csv", "read_table"])
    has_header = rng.choice([True, False])
    ncols = rng.choice([3, 4, 5])
    names = [f"c{i}" for i in range(ncols)]
    mode = rng.choice(["decimal_comma", "thousands_comma", "thousands_dot", "plain_dot"])

    if mode == "decimal_comma":
        decimal, thousands = ",", None
        sign = rng.choice(["", "-"])
        raw_val = f"{sign}{rng.randint(1, 99)},{rng.randint(1, 9)}"
    elif mode == "thousands_comma":
        decimal, thousands = ".", ","
        raw_val = f"{rng.randint(1, 9)},{rng.randint(100, 999)}"
    elif mode == "thousands_dot":
        decimal, thousands = ".", "."
        raw_val = f"{rng.randint(1, 9)}.{rng.randint(100, 999)}"
    else:
        decimal, thousands = ".", None
        raw_val = f"{rng.randint(1, 99)}.{rng.randint(1, 9)}"

    if rng.random() < 0.12:
        usecols = None
        selected = list(range(ncols))
    elif rng.random() < 0.65:
        # Bias toward dropping column 0 so index collisions are well-sampled
        k = rng.choice([2, min(3, ncols - 1)])
        selected = sorted(rng.sample(range(1, ncols), k))
        usecols_names = [names[i] for i in selected]
        if rng.random() < 0.35:
            rng.shuffle(usecols_names)
        usecols = usecols_names
    else:
        k = rng.choice([2, min(3, ncols)])
        selected = sorted(rng.sample(range(ncols), k))
        usecols_names = [names[i] for i in selected]
        if rng.random() < 0.35:
            rng.shuffle(usecols_names)
        usecols = usecols_names

    # Prefer picking a val_idx that can collide (val_idx < len(selected)) half the time
    collidable = [i for i in selected if i < len(selected)]
    if collidable and rng.random() < 0.7:
        val_idx = rng.choice(collidable)
        other_selected = [i for i in selected if i != val_idx]
        if val_idx < len(selected) and selected[val_idx] in other_selected and rng.random() < 0.8:
            date_idx = selected[val_idx]
        else:
            date_idx = rng.choice(other_selected)
    else:
        val_idx = rng.choice(selected)
        other_selected = [i for i in selected if i != val_idx]
        date_idx = rng.choice(other_selected)

    pd_style = rng.choice(["names", "names", "dict", "none"])
    if pd_style == "none":
        parse_dates = None
    elif pd_style == "dict":
        parse_dates = {"dt": [names[date_idx]]}
    else:
        parse_dates = [names[date_idx]]

    delim = "\t" if func == "read_table" else ","
    row_cells = []
    for i in range(ncols):
        if i == val_idx:
            cell = f'"{raw_val}"' if delim == "," else raw_val
        elif i == date_idx:
            cell = rng.choice(["20101010", "20200101", "20190515"])
        else:
            cell = '"dump"' if delim == "," else "dump"
        row_cells.append(cell)

    lines = []
    if has_header:
        lines.append(delim.join(names))
    lines.append(delim.join(row_cells))
    return {
        "text": "\n".join(lines),
        "func": func,
        "has_header": has_header,
        "names": names,
        "usecols": usecols,
        "parse_dates": parse_dates,
        "decimal": decimal,
        "thousands": thousands,
        "value_col": names[val_idx],
    }


def applies(p):
    if p["decimal"] == "." and p["thousands"] is None:
        return False
    if p["usecols"] is None or p["parse_dates"] is None:
        return False
    selected_orig = sorted(p["names"].index(c) for c in p["usecols"])
    if isinstance(p["parse_dates"], dict):
        date_cols = [c for cols in p["parse_dates"].values() for c in cols]
    else:
        date_cols = list(p["parse_dates"])
    val_orig = p["names"].index(p["value_col"])
    for dc in date_cols:
        dc_orig = p["names"].index(dc)
        post_pos = selected_orig.index(dc_orig)
        if post_pos == val_orig:
            return True
    return False


def workaround(p):
    import io
    import pandas as pd

    kwargs = {
        "engine": "python",
        "decimal": p["decimal"],
    }
    if p["thousands"] is not None:
        kwargs["thousands"] = p["thousands"]
    if not p["has_header"]:
        kwargs["names"] = p["names"]
        kwargs["header"] = None
    if p["usecols"] is not None:
        kwargs["usecols"] = p["usecols"]

    fn = getattr(pd, p["func"])
    df = fn(io.StringIO(p["text"]), **kwargs)
    if p["parse_dates"] is not None:
        if isinstance(p["parse_dates"], dict):
            for new_name, cols in p["parse_dates"].items():
                df[new_name] = pd.to_datetime(df[cols[0]], format="%Y%m%d")
        else:
            for col in p["parse_dates"]:
                df[col] = pd.to_datetime(df[col], format="%Y%m%d")
    val = df[p["value_col"]].tolist()[0]
    return val if isinstance(val, str) else round(float(val), 6)
