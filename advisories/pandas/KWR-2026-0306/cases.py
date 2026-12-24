"""Expanding DataFrame.loc assignment with repeated columns corrupts values (GH#58317)."""
import numbers


def cases():
    original_rows = [True, False, True]
    return [
        ("existing, new, duplicate (DataFrame)", True,
         {"key": ["B", "E", "B"], "rows": original_rows, "value": "frame"}),
        ("new column before duplicate (scalar)", True,
         {"key": ["E", "B", "B"], "rows": original_rows, "value": "scalar"}),
        ("duplicate of first column with new label", True,
         {"key": ["D", "E", "D"], "rows": original_rows, "value": "frame"}),
        ("several new and duplicate labels", True,
         {"key": ["B", "E", 1, "B", "C", "X", "C", 2, "C"],
          "rows": original_rows, "value": "frame"}),
        ("duplicate key but no new column", False,
         {"key": ["B", "C", "B"], "rows": original_rows, "value": "frame"}),
        ("new column but no duplicate key", False,
         {"key": ["B", "E", "C"], "rows": original_rows, "value": "frame"}),
        ("repeated new column only", False,
         {"key": ["E", "E"], "rows": original_rows, "value": "frame"}),
        ("unique existing columns with complete row alignment", False,
         {"key": ["B", "C"], "rows": [False, True, True], "value": "frame"}),
    ]


def _make_df(p):
    import pandas as pd

    cols = p.get("columns", ["D", "B", "C", "A"])
    nrows = p.get("nrows", 3)
    data = [[r * len(cols) + c + 1 for c in range(len(cols))] for r in range(nrows)]
    df = pd.DataFrame(data, columns=cols)
    dtype = p.get("dtype")
    if dtype:
        df = df.astype(dtype)
    return df


def _clean(values, pd):
    result = []
    for value in values:
        if isinstance(value, bool):
            result.append(value)
        elif value is None or pd.isna(value):
            result.append(None)
        elif isinstance(value, numbers.Real):
            result.append(float(value))
        else:
            result.append(repr(value))
    return result


def observed(p):
    import pandas as pd

    df = _make_df(p)
    rows = p["rows"]
    if p.get("value", "frame") == "scalar":
        value = 99
    else:
        value = pd.DataFrame(
            [[1, 2, 3, 4], [4, 5, 6, 7], [7, 8, 9, 10]],
            columns=["A", "B", "C", "X"],
            index=[3, 2, 1],
        )
    df.loc[rows, p["key"]] = value

    out = []
    for i, c in enumerate(df.columns):
        out.append([str(c), _clean(df.iloc[:, i].tolist(), pd)])
    return out


def expected(p):
    # pandas aligns a DataFrame RHS on row and column labels (missing rows/cols
    # become NaN) and broadcasts a scalar RHS to every selected cell. Unselected
    # rows and unmentioned columns keep their original values.
    cols = list(p.get("columns", ["D", "B", "C", "A"]))
    nrows = p.get("nrows", 3)
    orig = {
        c: [float(r * len(cols) + j + 1) for r in range(nrows)]
        for j, c in enumerate(cols)
    }
    item_cols = {
        "A": {3: 1.0, 2: 4.0, 1: 7.0},
        "B": {3: 2.0, 2: 5.0, 1: 8.0},
        "C": {3: 3.0, 2: 6.0, 1: 9.0},
        "X": {3: 4.0, 2: 7.0, 1: 10.0},
    }
    key = p["key"]
    rows = p["rows"]
    is_scalar = p.get("value", "frame") == "scalar"

    # When df.loc expands columns, existing columns keep their original order
    # with repeated labels inserted next to their first occurrence, and new
    # labels appended in order of first appearance.
    key_counts = {}
    for k in key:
        key_counts[k] = key_counts.get(k, 0) + 1

    final_cols = []
    for c in cols:
        final_cols.extend([c] * max(1, key_counts.get(c, 0)))
    seen_new = set()
    for k in key:
        if k not in orig and k not in seen_new:
            final_cols.extend([k] * key_counts[k])
            seen_new.add(k)

    out = []
    for c in final_cols:
        if c in orig:
            vals = list(orig[c])
        else:
            vals = [None] * nrows
        if c in key_counts:
            for r in range(nrows):
                if rows[r]:
                    if is_scalar:
                        vals[r] = 99.0
                    elif c in item_cols and r in item_cols[c]:
                        vals[r] = item_cols[c][r]
                    else:
                        vals[r] = None
        out.append([str(c), vals])
    return out
