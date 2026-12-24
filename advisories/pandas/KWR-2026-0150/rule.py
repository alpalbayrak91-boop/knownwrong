import math
import random


def _is_missing(k):
    return k is None or k == "__PD_NA__" or (isinstance(k, float) and math.isnan(k))


def sample(rng: random.Random):
    api = rng.choice(["from_records", "DataFrame_records", "DataFrame_dict", "from_dict_columns"])
    sib_kind = rng.choice(["str", "int", "float", "mixed", "tuple", "none"])
    miss = rng.choice([None, "nan", "__PD_NA__", "string_None", "no_miss"])

    shared_nan = float("nan")

    def make_miss():
        if miss == "nan":
            return shared_nan
        if miss == "__PD_NA__":
            return "__PD_NA__"
        if miss == "string_None":
            return "None"
        return None

    def sib_keys():
        if sib_kind == "str":
            return ["a", "b"][:rng.choice([1, 2])]
        if sib_kind == "int":
            return [1, 2][:rng.choice([1, 2])]
        if sib_kind == "float":
            return [1.5]
        if sib_kind == "mixed":
            return ["a", 2]
        if sib_kind == "tuple":
            return [(1, 2)]
        return []

    sk = sib_keys()
    if not sk and miss == "no_miss":
        sk = ["a"]

    if api in ("from_records", "DataFrame_records"):
        nrows = rng.randint(1, 3)
        records = []
        for r in range(nrows):
            d = {k: rng.choice([1, 2, 3, "x"]) for k in sk}
            if miss != "no_miss":
                if r == nrows - 1 or rng.random() < 0.7:
                    d[make_miss()] = rng.choice([10, 20, ["100"]])
            elif not d:
                d["a"] = 1
            records.append(d)
        return {"api": api, "records": records}
    else:
        inner = {k: rng.choice([1, 2, 3]) for k in sk}
        if miss != "no_miss":
            inner[make_miss()] = rng.choice([10, 20])
        elif not inner:
            inner["a"] = 1
        return {"api": api, "data": {"col": inner}}


def applies(p):
    api = p["api"]
    if api in ("from_records", "DataFrame_records"):
        all_keys = []
        for rec in p["records"]:
            for k in rec:
                all_keys.append(k)
    else:
        all_keys = list(p["data"]["col"].keys())

    missing_keys = [k for k in all_keys if _is_missing(k)]
    if not missing_keys:
        return False

    non_missing = [k for k in all_keys if not _is_missing(k)]
    has_none = any(k is None for k in missing_keys)
    has_nan = any(isinstance(k, float) and math.isnan(k) for k in missing_keys)
    has_na = any(k == "__PD_NA__" for k in missing_keys)

    if not non_missing:
        # Only nan fails by itself; None-only and pd.NA-only stay object dtype.
        return has_nan

    kinds = set()
    for k in non_missing:
        if isinstance(k, str):
            kinds.add("str")
        elif isinstance(k, bool):
            kinds.add("bool")
        elif isinstance(k, int):
            kinds.add("int")
        elif isinstance(k, float):
            kinds.add("float")
        else:
            kinds.add("other")

    if kinds == {"str"}:
        return True
    if kinds == {"int"} or kinds == {"float"}:
        return has_none or has_nan
    return False


def workaround(p):
    import pandas as pd

    sentinel = "__kw_missing_key__"

    def replace_missing(d):
        out = {}
        for k, v in d.items():
            if _is_missing(k):
                out[sentinel] = v
            else:
                out[k] = v
        return out

    def norm_cell(v):
        if isinstance(v, list):
            return v
        if pd.isna(v):
            return None
        if isinstance(v, float) and v.is_integer():
            return int(v)
        return v

    api = p["api"]
    if api in ("from_records", "DataFrame_records"):
        recs = [replace_missing(r) for r in p["records"]]
        df = pd.DataFrame.from_records(recs) if api == "from_records" else pd.DataFrame(recs)
        target_col = sentinel if sentinel in df.columns else df.columns[-1]
        return [norm_cell(v) for v in df[target_col].tolist()]
    else:
        data = {col: replace_missing(inner) for col, inner in p["data"].items()}
        df = pd.DataFrame.from_dict(data, orient="columns") if api == "from_dict_columns" else pd.DataFrame(data)
        return [norm_cell(v) for v in df["col"].tolist()]
