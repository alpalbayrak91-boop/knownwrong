"""Mixed Timestamp/datetime and date targets miss present dates in DatetimeIndex lookup."""
import datetime


def cases():
    return [
        ("with freq, Timestamp then date", True,
         {"op": "get_indexer", "idx_order": "mono_inc_freq",
          "start": "2020-01-01", "n": 400,
          "targets": [["ts", "2020-04-20"], ["date", "2020-04-21"]]}),
        ("without freq, datetime then date", True,
         {"op": "get_indexer", "idx_order": "mono_inc_nofreq",
          "start": "2020-01-01", "n": 400,
          "targets": [["dt", "2020-04-20"], ["date", "2020-04-22"]]}),
        ("Series.reindex, non-monotonic index, Timestamp then date", True,
         {"op": "series_reindex", "idx_order": "nonmono",
          "start": "2020-01-01", "n": 400,
          "targets": [["ts", "2020-04-20"], ["date", "2020-04-22"]]}),
        ("date before Timestamp is unaffected", False,
         {"op": "get_indexer", "idx_order": "mono_inc_nofreq",
          "start": "2020-01-01", "n": 400,
          "targets": [["date", "2020-04-20"], ["ts", "2020-04-22"]]}),
        ("only date objects", False,
         {"op": "get_indexer", "idx_order": "mono_inc_freq",
          "start": "2020-01-01", "n": 400,
          "targets": [["date", "2020-04-20"], ["date", "2020-04-21"]]}),
        ("only Timestamp objects", False,
         {"op": "get_indexer", "idx_order": "nonmono",
          "start": "2020-01-01", "n": 400,
          "targets": [["ts", "2020-04-20"], ["ts", "2020-04-22"]]}),
    ]


def _index_days(p):
    base = datetime.date.fromisoformat(p["start"])
    n = p["n"]
    order = p["idx_order"]
    if order == "mono_inc_freq":
        return [(base + datetime.timedelta(days=i)).isoformat() for i in range(n)]
    days = [(base + datetime.timedelta(days=i * 2)).isoformat() for i in range(n)]
    if order == "mono_dec_nofreq":
        return list(reversed(days))
    if order == "nonmono":
        return [days[-1], days[0]] + days[1:-1]
    if order == "dup":
        return days[:2] + [days[1]] + days[2:]
    return days


def _build_targets(raw_targets):
    import pandas as pd

    targets = []
    for kind, text in raw_targets:
        if kind == "ts":
            targets.append(pd.Timestamp(text))
        elif kind == "dt":
            targets.append(datetime.datetime.strptime(text, "%Y-%m-%d"))
        elif kind == "date":
            targets.append(datetime.date.fromisoformat(text))
        else:
            targets.append(pd.NaT)
    return targets


def observed(p):
    import pandas as pd

    days = _index_days(p)
    if p["idx_order"] == "mono_inc_freq":
        idx = pd.date_range(days[0], periods=len(days), freq="D")
    else:
        idx = pd.DatetimeIndex(days)
    targets = _build_targets(p["targets"])
    op = p["op"]
    if op == "get_indexer":
        return [int(v) for v in idx.get_indexer(targets)]
    if op == "get_indexer_for":
        return [int(v) for v in idx.get_indexer_for(targets)]
    if op == "series_reindex":
        s = pd.Series(list(range(len(idx))), index=idx)
        return [None if pd.isna(v) else int(v) for v in s.reindex(targets).tolist()]
    df = pd.DataFrame({"v": list(range(len(idx)))}, index=idx)
    return [None if pd.isna(v) else int(v) for v in df.reindex(targets)["v"].tolist()]


def expected(p):
    days = _index_days(p)
    pos = {}
    for i, d in enumerate(days):
        pos.setdefault(d, []).append(i)
    op = p["op"]
    if op == "get_indexer_for":
        out = []
        for kind, text in p["targets"]:
            if kind == "nat" or text not in pos:
                out.append(-1)
            else:
                out.extend(pos[text])
        return out
    if op in ("series_reindex", "df_reindex"):
        out = []
        for kind, text in p["targets"]:
            if kind == "nat" or text not in pos:
                out.append(None)
            else:
                out.append(pos[text][0])
        return out
    return [
        -1 if kind == "nat" or text not in pos else pos[text][0]
        for kind, text in p["targets"]
    ]
