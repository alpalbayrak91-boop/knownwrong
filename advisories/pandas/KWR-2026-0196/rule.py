import random


def sample(rng: random.Random):
    op = rng.choice(["mul", "add", "sub", "div", "truediv", "floordiv", "mod", "pow", "mi_join"])
    container = "DataFrame" if op == "mi_join" else rng.choice(["DataFrame", "Series"])
    date_pair = rng.choice([
        ("2019-01-31", "2019-02-01"),
        ("2020-03-31", "2020-04-01"),
        ("2021-06-30", "2021-07-01"),
        ("2019-03-01", "2019-02-01"),
        ("2020-05-01", "2020-04-01"),
    ])
    first, common = date_pair
    cutoff = rng.choice([first, common])
    codes = rng.choice([["A"], ["A", "B"], ["A", "B", "C"]])
    deep_first = rng.choice([True, False])
    sort = rng.random() < 0.25
    base = rng.choice([10.0, 50.0, 100.0, 8.0])
    weight = rng.choice([0.25, 0.5, 0.75])
    return {
        "first": first,
        "common": common,
        "cutoff": cutoff,
        "base": base,
        "weight": weight,
        "op": op,
        "deep_first": deep_first,
        "codes": codes,
        "sort": sort,
        "container": container,
    }


def applies(p):
    # Bug requires:
    # 1. Not explicitly sorted after join/op
    # 2. Left index has duplicate keys in the shared (ref, date) level (len(codes) >= 2 and deep_first)
    # 3. Right index introduces a date strictly earlier than left's common date (first < common)
    if p["sort"]:
        return False
    if not p["deep_first"]:
        return False
    if len(p["codes"]) < 2:
        return False
    return p["first"] < p["common"]


def workaround(p):
    import pandas as pd

    shallow = pd.DataFrame({
        "ref": ["ref", "ref"],
        "date": pd.to_datetime([p["first"], p["common"]]),
        "value": [p["base"], p["base"]],
    }).set_index(["ref", "date"])
    deep = pd.DataFrame({
        "ref": ["ref"] * len(p["codes"]),
        "date": pd.to_datetime([p["common"]] * len(p["codes"])),
        "code": list(p["codes"]),
        "value": [p["weight"] if i == 0 else 1.0 - p["weight"] for i in range(len(p["codes"]))],
    }).set_index(["ref", "date", "code"])

    if p["op"] == "mi_join":
        left_idx = deep.droplevel("code").index if p["deep_first"] else shallow.index
        right_idx = shallow.index if p["deep_first"] else deep.droplevel("code").index
        res_idx = left_idx.join(right_idx, how="outer")
        res_idx = pd.MultiIndex.from_tuples(sorted(res_idx.tolist()), names=res_idx.names)
        return {
            "levels": [lvl.strftime("%Y-%m-%d").tolist() if hasattr(lvl, "strftime") else [str(x) for x in lvl.tolist()]
                       for lvl in res_idx.levels],
        }

    left, right = (deep, shallow) if p["deep_first"] else (shallow, deep)
    if p["container"] == "Series":
        joined = getattr(left["value"], p["op"])(right["value"]).to_frame("value")
    else:
        joined = getattr(left, p["op"])(right)
    joined = joined.sort_index()
    codes = ["A"]
    sliced = (joined.query("code in @codes")
                    .reset_index("ref", drop=True)
                    .get("value")
                    .loc[:p["cutoff"]])
    return {
        "levels": [lvl.strftime("%Y-%m-%d").tolist() if hasattr(lvl, "strftime") else [str(x) for x in lvl.tolist()]
                   for lvl in joined.index.levels],
        "sliced": [float(v) for v in sliced.tolist()],
    }
