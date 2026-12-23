"""Expanding DataFrame.loc assignment with repeated columns corrupts values (GH#58317)."""
import numbers


def cases():
    original_rows = [True, False, True]
    return [
        ("existing, new, duplicate", True,
         {"key": ["B", "E", "B"], "rows": original_rows}),
        ("extra new column before duplicate", True,
         {"key": ["B", "E", 1, "B"], "rows": original_rows}),
        ("several new and duplicate labels", True,
         {"key": ["B", "E", 1, "B", "C", "X", "C", 2, "C"],
          "rows": original_rows}),
        ("duplicate key but no new column", False,
         {"key": ["B", "C", "B"], "rows": original_rows}),
        ("new column but no duplicate key", False,
         {"key": ["B", "E", "C"], "rows": original_rows}),
        ("unique existing columns with complete row alignment", False,
         {"key": ["B", "C"], "rows": [False, True, True]}),
    ]


def observed(p):
    import pandas as pd

    df = pd.DataFrame(
        [[1, 2, 3, 4], [4, 5, 6, 7], [7, 8, 9, 10]],
        columns=["D", "B", "C", "A"],
    )
    item = pd.DataFrame(
        [[1, 2, 3, 4], [4, 5, 6, 7], [7, 8, 9, 10]],
        columns=["A", "B", "C", "X"],
        index=[3, 2, 1],
    )
    df.loc[p["rows"], p["key"]] = item

    def clean(values):
        result = []
        for value in values:
            if isinstance(value, numbers.Real):
                result.append(None if pd.isna(value) else float(value))
            elif value is None:
                result.append(None)
            else:
                # Affected releases can put empty bytes objects into
                # previously numeric columns.
                result.append(repr(value))
        return result

    # A is never an assignment target. The last B column also checks the copy
    # introduced when the column key repeats B.
    a_values = df.loc[:, ["A"]].iloc[:, 0].tolist()
    b_values = df.loc[:, ["B"]].iloc[:, -1].tolist()
    return {"A": clean(a_values), "B": clean(b_values)}


def expected(p):
    # pandas documents: "Setting values with a DataFrame aligns on both row and
    # column labels." The item's B values are keyed by its row labels. A selected
    # row absent from item receives NaN; an unselected row retains its old value.
    item_b = {3: 2.0, 2: 5.0, 1: 8.0}
    b = [2.0, 5.0, 8.0]
    for row, selected in enumerate(p["rows"]):
        if selected and "B" in p["key"]:
            b[row] = item_b[row] if row in item_b else None

    # None of the column keys names A, so assignment must leave A untouched.
    return {"A": [4.0, 7.0, 10.0], "B": b}
