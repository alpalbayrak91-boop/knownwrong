"""select_dtypes(include=float) and axis=1 window ops drop float32/Float32 (and float16) columns."""


def cases():
    d = [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]
    return [
        ("ewm.mean float32 axis=1", True,
         {"op": "ewm_mean", "data": d, "dtype": "float32", "axis": 1, "alpha": 0.5, "adjust": True}),
        ("ewm.mean Float32 axis=1 adjust=False", True,
         {"op": "ewm_mean", "data": d, "dtype": "Float32", "axis": 1, "alpha": 0.5, "adjust": False}),
        ("rolling.sum float32 axis=1", True,
         {"op": "rolling_sum", "data": d, "dtype": "float32", "axis": 1, "window": 2}),
        ("expanding.sum float32 axis=1", True,
         {"op": "expanding_sum", "data": d, "dtype": "float32", "axis": 1}),
        ("select_dtypes include=float with float32", True,
         {"op": "select_dtypes", "dtypes": {"a": "float64", "b": "float32", "c": "int64"}, "mode": "include", "target": "float"}),
        ("select_dtypes exclude='float' with Float32", True,
         {"op": "select_dtypes", "dtypes": {"a": "float64", "b": "Float32", "c": "int64"}, "mode": "exclude", "target": "float"}),
        ("ewm.mean float64 axis=1", False,
         {"op": "ewm_mean", "data": d, "dtype": "float64", "axis": 1, "alpha": 0.5, "adjust": True}),
        ("ewm.mean float32 axis=0", False,
         {"op": "ewm_mean", "data": d, "dtype": "float32", "axis": 0, "alpha": 0.5, "adjust": True}),
        ("rolling.sum float64 axis=1", False,
         {"op": "rolling_sum", "data": d, "dtype": "float64", "axis": 1, "window": 2}),
        ("select_dtypes include='floating' with float32", False,
         {"op": "select_dtypes", "dtypes": {"a": "float64", "b": "float32", "c": "int64"}, "mode": "include", "target": "floating"}),
    ]


def _ewm_seq(seq, alpha, adjust):
    if adjust:
        num = 0.0
        den = 0.0
        out = []
        for x in seq:
            num = x + (1.0 - alpha) * num
            den = 1.0 + (1.0 - alpha) * den
            out.append(num / den)
        return out
    out = [float(seq[0])]
    for x in seq[1:]:
        out.append((1.0 - alpha) * out[-1] + alpha * x)
    return out


def expected(p):
    op = p["op"]
    if op == "select_dtypes":
        dtypes = p["dtypes"]
        target = p["target"]
        if target == "float":
            match = {"float64", "float32", "Float64", "Float32"}
        else:
            match = {"float64", "float32", "float16", "Float64", "Float32"}
        if p["mode"] == "include":
            return [k for k, v in dtypes.items() if v in match]
        return [k for k, v in dtypes.items() if v not in match]

    data = p["data"]
    axis = p["axis"]
    if op == "ewm_mean":
        alpha, adjust = p["alpha"], p["adjust"]
        if axis == 1:
            return [_ewm_seq(row, alpha, adjust) for row in data]
        cols = [[row[j] for row in data] for j in range(len(data[0]))]
        sm = [_ewm_seq(c, alpha, adjust) for c in cols]
        return [[sm[j][i] for j in range(len(cols))] for i in range(len(data))]

    if op == "rolling_sum":
        w = p["window"]
        def rsum(seq):
            return [None if i + 1 < w else float(sum(seq[i + 1 - w:i + 1])) for i in range(len(seq))]
        if axis == 1:
            return [rsum(row) for row in data]
        cols = [[row[j] for row in data] for j in range(len(data[0]))]
        sm = [rsum(c) for c in cols]
        return [[sm[j][i] for j in range(len(cols))] for i in range(len(data))]

    # expanding_sum
    def esum(seq):
        s = 0.0
        out = []
        for x in seq:
            s += x
            out.append(float(s))
        return out
    if axis == 1:
        return [esum(row) for row in data]
    cols = [[row[j] for row in data] for j in range(len(data[0]))]
    sm = [esum(c) for c in cols]
    return [[sm[j][i] for j in range(len(cols))] for i in range(len(data))]


def observed(p):
    import inspect
    import pandas as pd

    op = p["op"]
    if op == "select_dtypes":
        df = pd.DataFrame({k: pd.Series([1.0, 2.0], dtype=v) if v != "int64" else pd.Series([1, 2], dtype=v)
                           for k, v in p["dtypes"].items()})
        if p["mode"] == "include":
            return list(df.select_dtypes(include=p["target"]).columns)
        return list(df.select_dtypes(exclude=p["target"]).columns)

    df = pd.DataFrame(p["data"]).astype(p["dtype"])
    axis = p["axis"]
    if op == "ewm_mean":
        kw = {"alpha": p["alpha"], "adjust": p["adjust"]}
        if axis == 0:
            r = df.ewm(**kw).mean()
        elif "axis" in inspect.signature(pd.DataFrame.ewm).parameters:
            r = df.ewm(axis=1, **kw).mean()
        else:
            r = df.T.ewm(**kw).mean().T
    elif op == "rolling_sum":
        w = p["window"]
        if axis == 0:
            r = df.rolling(w).sum()
        elif "axis" in inspect.signature(pd.DataFrame.rolling).parameters:
            r = df.rolling(w, axis=1).sum()
        else:
            r = df.T.rolling(w).sum().T
    else:
        if axis == 0:
            r = df.expanding().sum()
        elif "axis" in inspect.signature(pd.DataFrame.expanding).parameters:
            r = df.expanding(axis=1).sum()
        else:
            r = df.T.expanding().sum().T
    return [[None if pd.isna(v) else float(v) for v in row] for row in r.to_numpy().tolist()]
