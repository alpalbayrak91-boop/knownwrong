"""pandas.DataFrame, DataFrame.from_records, and DataFrame.from_dict(orient='columns') lose values stored under
missing dictionary keys (None, NaN, pd.NA) when pandas infers a homogeneous key Index dtype."""
import math

_NAN = float("nan")


def _is_missing_key(key):
    if key is None or key == "__PD_NA__":
        return True
    if isinstance(key, float) and math.isnan(key):
        return True
    return False


def cases():
    return [
        ("from_records, None key with list values", True,
         {"api": "from_records",
          "records": [{"fieldA": "X", "fieldB": "Y", None: ["1000"]},
                      {"fieldA": "Z", "fieldB": "", None: ["900"]}]}),
        ("from_records, None key with scalar values", True,
         {"api": "from_records",
          "records": [{"fieldA": "X", None: "1000"},
                      {"fieldA": "Z", None: "900"}]}),
        ("DataFrame(list of dicts), pd.NA key with str sibling", True,
         {"api": "DataFrame_records",
          "records": [{"a": 1, "__PD_NA__": 2},
                      {"a": 3, "__PD_NA__": 4}]}),
        ("DataFrame(list of dicts), NaN key with int sibling", True,
         {"api": "DataFrame_records",
          "records": [{1: 10, _NAN: 20},
                      {1: 30, _NAN: 40}]}),
        ("DataFrame(dict of dicts), None row key with str sibling", True,
         {"api": "DataFrame_dict",
          "data": {"col": {"row1": 1, None: 2, "row3": 3}}}),
        ("from_dict(orient='columns'), None row key", True,
         {"api": "from_dict_columns",
          "data": {"col": {"row1": 1, None: 2}}}),
        ("ordinary string keys only", False,
         {"api": "from_records",
          "records": [{"fieldA": "X", "fieldB": "Y"},
                      {"fieldA": "Z", "fieldB": ""}]}),
        ("string 'None' key rather than None", False,
         {"api": "from_records",
          "records": [{"fieldA": "X", "None": "1000"},
                      {"fieldA": "Z", "None": "900"}]}),
        ("None is a value rather than a key", False,
         {"api": "from_records",
          "records": [{"fieldA": "X", "fieldB": None},
                      {"fieldA": "Z", "fieldB": "Y"}]}),
        ("None key only (object index kept)", False,
         {"api": "from_records",
          "records": [{None: 1}, {None: 2}]}),
        ("mixed str and int sibling keys with None", False,
         {"api": "DataFrame_records",
          "records": [{"a": 1, 2: 10, None: 20}]}),
    ]


def _materialize_key(key, pd):
    return pd.NA if key == "__PD_NA__" else key


def _materialize_dict(d, pd):
    return {_materialize_key(k, pd): v for k, v in d.items()}


def _norm_cell(v, pd):
    if isinstance(v, list):
        return v
    if pd.isna(v):
        return None
    if isinstance(v, float) and v.is_integer():
        return int(v)
    return v


def observed(p):
    import pandas as pd

    api = p["api"]
    if api in ("from_records", "DataFrame_records"):
        recs = [_materialize_dict(r, pd) for r in p["records"]]
        df = pd.DataFrame.from_records(recs) if api == "from_records" else pd.DataFrame(recs)
        target_pos = -1
        for i, c in enumerate(df.columns):
            if pd.isna(c):
                target_pos = i
                break
        vals = df.iloc[:, target_pos].tolist()
        return [_norm_cell(v, pd) for v in vals]
    else:
        data = {col: _materialize_dict(inner, pd) for col, inner in p["data"].items()}
        if api == "from_dict_columns":
            df = pd.DataFrame.from_dict(data, orient="columns")
        else:
            df = pd.DataFrame(data)
        vals = df["col"].tolist()
        return [_norm_cell(v, pd) for v in vals]


def expected(p):
    # Every key actually present in the input dicts must retain its stored values;
    # only dicts that genuinely lack that key receive None.
    api = p["api"]
    if api in ("from_records", "DataFrame_records"):
        keys = []
        for rec in p["records"]:
            for k in rec:
                if not any(k is e or (isinstance(k, float) and math.isnan(k) and isinstance(e, float) and math.isnan(e)) or k == e for e in keys):
                    keys.append(k)
        target = next((k for k in keys if _is_missing_key(k)), keys[-1])
        out = []
        for rec in p["records"]:
            found = False
            for k, v in rec.items():
                if k is target or (
                    isinstance(k, float) and math.isnan(k) and isinstance(target, float) and math.isnan(target)
                ) or k == target:
                    out.append(v)
                    found = True
                    break
            if not found:
                out.append(None)
        return out
    else:
        return list(p["data"]["col"].values())
