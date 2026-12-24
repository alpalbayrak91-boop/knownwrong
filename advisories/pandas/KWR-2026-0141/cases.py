"""PeriodArray._sub_period multiplied ordinal differences by self.freq instead of self.freq.base."""


def cases():
    return [
        ("2h PeriodIndex - Period", True, {
            "container": "PeriodIndex", "op": "sub", "freq": "2h", "ordinals": [0, 1, 2], "other": 0,
        }),
        ("3D Series - Period with rsub", True, {
            "container": "Series", "op": "rsub", "freq": "3D", "ordinals": [0, 1, 2, 3], "other": 1,
        }),
        ("2min PeriodArray - Period, length 1", True, {
            "container": "PeriodArray", "op": "sub", "freq": "2min", "ordinals": [5], "other": 2,
        }),
        ("2h PeriodIndex with NaT - Period", True, {
            "container": "PeriodIndex", "op": "sub", "freq": "2h", "ordinals": [0, None, 2], "other": 0,
        }),
        ("1h PeriodIndex, multiplier one", False, {
            "container": "PeriodIndex", "op": "sub", "freq": "1h", "ordinals": [0, 1, 2], "other": 0,
        }),
        ("2h PeriodIndex, all equal to Period", False, {
            "container": "PeriodIndex", "op": "sub", "freq": "2h", "ordinals": [1, 1, 1], "other": 1,
        }),
        ("2h PeriodIndex, subtract NaT", False, {
            "container": "PeriodIndex", "op": "sub", "freq": "2h", "ordinals": [0, 1, 2], "other": None,
        }),
    ]


def _multiplier(freq):
    end = 0
    while end < len(freq) and freq[end].isdigit():
        end += 1
    return int(freq[:end]) if end > 0 else 1


def _make_obj(pd, p):
    base = pd.period_range("2021-01-01", periods=10, freq=p["freq"])
    vals = [pd.NaT if o is None else base[o] for o in p["ordinals"]]
    pi = pd.PeriodIndex(vals, freq=p["freq"])
    other = pd.NaT if p["other"] is None else base[p["other"]]
    if p["container"] == "PeriodIndex":
        return pi, other
    if p["container"] == "PeriodArray":
        return pi.array, other
    if p["container"] == "Series":
        return pd.Series(pi), other
    if p["container"] == "DataFrame":
        return pd.DataFrame({"p": pi}), other
    raise ValueError(p["container"])


def _to_out(diff, container):
    vals = diff["p"] if container == "DataFrame" else diff
    return [None if str(d) == "NaT" else int(d.n) for d in vals]


def observed(p):
    import pandas as pd

    obj, other = _make_obj(pd, p)
    op = p["op"]
    if op == "sub":
        diff = obj - other
    elif op == "rsub":
        diff = other - obj
    elif op == "m_sub":
        diff = obj.sub(other)
    elif op == "m_rsub":
        diff = obj.rsub(other)
    else:
        raise ValueError(op)
    return _to_out(diff, p["container"])


def expected(p):
    mult = _multiplier(p["freq"])
    other = p["other"]
    sign = -1 if p["op"] in ("rsub", "m_rsub") else 1
    if other is None:
        return [None for _ in p["ordinals"]]
    return [None if o is None else sign * (o - other) * mult for o in p["ordinals"]]
