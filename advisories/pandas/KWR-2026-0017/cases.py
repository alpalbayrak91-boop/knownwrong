"""DataFrameGroupBy std/sem/skew/mad with as_index=False corrupts numeric grouping key columns."""


def cases():
    constant = {"keys": [1, 1, 1, 2, 2, 2, 3, 3, 3], "vals": [5, 5, 5, 5, 5, 5, 5, 5, 5]}
    varying = {"keys": [1, 1, 1, 2, 2, 2, 3, 3, 3], "vals": [1, 2, 6, 2, 3, 7, 5, 6, 10]}
    return [
        ("df.std, as_index=False", True, dict(varying, op="std", as_index=False, method="direct", select=False, ddof=1)),
        ("df.sem, as_index=False, keys [0, 1]", True, {"keys": [0, 0, 1, 1], "vals": [1, 3, 2, 4], "op": "sem", "as_index": False, "method": "direct", "select": False, "ddof": 1}),
        ("df['b'].std, as_index=False", True, dict(constant, op="std", as_index=False, method="direct", select=True, ddof=0)),
        ("df.agg('sem'), as_index=False", True, dict(varying, op="sem", as_index=False, method="agg", select=False, ddof=1)),
        ("df.skew, as_index=False", True, dict(varying, op="skew", as_index=False, method="direct", select=False, ddof=1)),
        ("df.mad, as_index=False", True, dict(varying, op="mad", as_index=False, method="direct", select=False, ddof=1)),
        ("df.std, as_index=True", False, dict(varying, op="std", as_index=True, method="direct", select=False, ddof=1)),
        ("df.std, as_index=False, keys [0, 1] fixed points of sqrt", False, {"keys": [0, 0, 1, 1], "vals": [1, 3, 2, 4], "op": "std", "as_index": False, "method": "direct", "select": False, "ddof": 1}),
        ("df.skew, as_index=False, key [0] with 3 rows", False, {"keys": [0, 0, 0], "vals": [1, 2, 6], "op": "skew", "as_index": False, "method": "direct", "select": False, "ddof": 1}),
        ("df.var, as_index=False is unaffected", False, dict(varying, op="var", as_index=False, method="direct", select=False, ddof=1)),
    ]


def observed(p):
    import pandas as pd

    df = pd.DataFrame({"a": p["keys"], "b": p["vals"]})
    as_index = p.get("as_index", False)
    gb = df.groupby("a", as_index=as_index)
    obj = gb["b"] if p.get("select", False) else gb
    op = p["op"]
    if p.get("method", "direct") == "agg":
        result = obj.agg(op)
    elif p.get("method") == "aggregate":
        result = obj.aggregate(op)
    elif op in ("skew", "mad"):
        result = getattr(obj, op)()
    else:
        result = getattr(obj, op)(ddof=p.get("ddof", 1))
    if as_index:
        result = result.reset_index()
    return [
        [None if pd.isna(row[0]) else round(float(row[0]), 6),
         None if pd.isna(row[1]) else round(float(row[1]), 6)]
        for row in result[["a", "b"]].values.tolist()
    ]


def expected(p):
    groups = {}
    for key, value in zip(p["keys"], p["vals"]):
        groups.setdefault(key, []).append(float(value))

    ddof = p.get("ddof", 1)
    op = p["op"]
    out = []
    for key in sorted(groups):
        xs = groups[key]
        n = len(xs)
        mean = sum(xs) / n
        if op == "mad":
            agg = sum(abs(x - mean) for x in xs) / n
        elif op == "skew":
            if n < 3:
                agg = None
            else:
                s2 = sum((x - mean) ** 2 for x in xs) / (n - 1)
                if s2 == 0.0:
                    agg = 0.0
                else:
                    m3 = sum((x - mean) ** 3 for x in xs)
                    agg = (n / ((n - 1) * (n - 2))) * m3 / (s2 ** 1.5)
        else:
            var = sum((x - mean) ** 2 for x in xs) / (n - ddof)
            if op == "var":
                agg = var
            elif op == "std":
                agg = var ** 0.5
            else:
                agg = (var ** 0.5) / (n ** 0.5)
        out.append([round(float(key), 6), None if agg is None else round(float(agg), 6)])
    return out
