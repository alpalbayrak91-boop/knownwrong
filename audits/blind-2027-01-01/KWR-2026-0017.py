def applies(p):
    if p.get("as_index", False):
        return False
    op = p["op"]
    if op not in ("std", "sem", "skew", "mad"):
        return False
    counts = {}
    for k in p["keys"]:
        counts[k] = counts.get(k, 0) + 1
    if op == "std":
        return any(k not in (0, 1) for k in counts)
    if op == "sem":
        return any(k != 1 for k in counts)
    if op == "mad":
        return any(k != 0 for k in counts)
    return any(k != 0 or cnt < 3 for k, cnt in counts.items())


def workaround(p):
    import pandas as pd

    df = pd.DataFrame({"a": p["keys"], "b": p["vals"]})
    gb = df.groupby("a", as_index=True)
    obj = gb["b"] if p.get("select", False) else gb
    op = p["op"]
    m = p.get("method", "direct")
    if m in ("agg", "aggregate"):
        res = getattr(obj, m)(op).reset_index()
    elif op in ("skew", "mad"):
        res = getattr(obj, op)().reset_index()
    else:
        res = getattr(obj, op)(ddof=p.get("ddof", 1)).reset_index()
    return [
        [None if pd.isna(r[0]) else round(float(r[0]), 6),
         None if pd.isna(r[1]) else round(float(r[1]), 6)]
        for r in res[["a", "b"]].values.tolist()
    ]
