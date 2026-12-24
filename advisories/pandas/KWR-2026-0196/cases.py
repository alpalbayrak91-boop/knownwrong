"""MultiIndex.join (and align / binary ops calling it) leaves level arrays unsorted when left has duplicates and right adds earlier keys."""


def _payload(first, common, cutoff, base, weight, op="mul", deep_first=True,
             codes=("A", "B"), sort=False, container="DataFrame"):
    return {
        "first": first,
        "common": common,
        "cutoff": cutoff,
        "base": base,
        "weight": weight,
        "op": op,
        "deep_first": deep_first,
        "codes": list(codes),
        "sort": sort,
        "container": container,
    }


def cases():
    return [
        ("df.mul deep first, 2019 dates", True,
         _payload("2019-01-31", "2019-02-01", "2019-01-31", 100.0, 0.75, op="mul")),
        ("df.add deep first, 2020 dates", True,
         _payload("2020-03-31", "2020-04-01", "2020-03-31", 50.0, 0.5, op="add")),
        ("df.sub deep first, 2021 dates", True,
         _payload("2021-06-30", "2021-07-01", "2021-06-30", 8.0, 0.25, op="sub")),
        ("Series.mul deep first", True,
         _payload("2019-01-31", "2019-02-01", "2019-01-31", 100.0, 0.75, op="mul", container="Series")),
        ("MultiIndex.join outer dup rev", True,
         _payload("2019-01-31", "2019-02-01", "2019-01-31", 100.0, 0.75, op="mi_join")),
        ("DataFrame.align outer dup rev", True,
         _payload("2019-01-31", "2019-02-01", "2019-01-31", 100.0, 0.75, op="align", container="DataFrame")),
        ("Series.align outer dup rev", True,
         _payload("2019-01-31", "2019-02-01", "2019-01-31", 100.0, 0.75, op="align", container="Series")),
        ("shallower frame on the left", False,
         _payload("2019-01-31", "2019-02-01", "2019-01-31", 100.0, 0.75, deep_first=False)),
        ("single code (no duplicate on left)", False,
         _payload("2019-01-31", "2019-02-01", "2019-01-31", 100.0, 0.75, codes=("A",))),
        ("product explicitly sorted before slicing", False,
         _payload("2021-06-30", "2021-07-01", "2021-06-30", 8.0, 0.25, sort=True)),
        ("earlier key on left (no inversion)", False,
         _payload("2019-03-01", "2019-02-01", "2019-01-31", 100.0, 0.75, op="mi_join")),
    ]


def _apply_op(op, a, b):
    if op == "add":
        return a + b
    if op == "sub":
        return a - b
    if op == "mul":
        return a * b
    if op in ("div", "truediv"):
        return a / b
    if op == "floordiv":
        return a // b
    if op == "mod":
        return a % b
    if op == "pow":
        return a ** b
    raise ValueError("unknown op: " + str(op))


def _build_and_run(p, force_sort=False):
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
        if force_sort or p["sort"]:
            res_idx = pd.MultiIndex.from_tuples(sorted(res_idx.tolist()), names=res_idx.names)
        return {
            "levels": [lvl.strftime("%Y-%m-%d").tolist() if hasattr(lvl, "strftime") else [str(x) for x in lvl.tolist()]
                       for lvl in res_idx.levels],
        }

    left, right = (deep, shallow) if p["deep_first"] else (shallow, deep)
    if p["op"] == "align":
        if p["container"] == "Series":
            a_left, _ = left["value"].align(right["value"], join="outer")
            joined = a_left.to_frame("value")
        else:
            a_left, _ = left.align(right, join="outer")
            joined = a_left
        if force_sort or p["sort"]:
            joined = joined.sort_index()
        return {
            "levels": [lvl.strftime("%Y-%m-%d").tolist() if hasattr(lvl, "strftime") else [str(x) for x in lvl.tolist()]
                       for lvl in joined.index.levels],
        }

    if p["container"] == "Series":
        left_s, right_s = left["value"], right["value"]
        joined = getattr(left_s, p["op"])(right_s).to_frame("value")
    else:
        joined = getattr(left, p["op"])(right)
    if force_sort or p["sort"]:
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


def observed(p):
    return _build_and_run(p, force_sort=False)


def expected(p):
    dates = sorted({p["first"], p["common"]})
    if p["op"] == "mi_join":
        return {"levels": [["ref"], dates]}
    codes_sorted = sorted(p["codes"])
    levels = [["ref"], dates, codes_sorted]
    if p["op"] == "align":
        return {"levels": levels}
    left_val, right_val = (p["weight"], p["base"]) if p["deep_first"] else (p["base"], p["weight"])
    val = float(_apply_op(p["op"], left_val, right_val))
    sliced = [val] if p["common"] <= p["cutoff"] else []
    return {"levels": levels, "sliced": sliced}
