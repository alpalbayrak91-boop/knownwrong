"""pandas: groupby combining pd.Grouper(..., freq=...) on datetime/timedelta with another key truncates .groups."""
import datetime


def cases():
    return [
        ("two daily bins, six rows", True,
         {"times": ["2000-01-01T00:00", "2000-01-01T09:00", "2000-01-01T18:00",
                    "2000-01-02T03:00", "2000-01-02T12:00", "2000-01-02T21:00"],
          "ids": ["a", "b", "a", "b", "a", "b"],
          "freq": "D", "mode": "grouper_and_id", "order": "grouper_first", "api": "df", "sort": True}),
        ("reversed key order [id, Grouper]", True,
         {"times": ["2000-01-01T00:00", "2000-01-01T12:00",
                    "2000-01-02T00:00", "2000-01-02T12:00"],
          "ids": ["x", "y", "x", "y"],
          "freq": "D", "mode": "grouper_and_id", "order": "id_first", "api": "df", "sort": True}),
        ("several ids in a single daily bin", True,
         {"times": ["2000-01-01T00:00", "2000-01-01T06:00", "2000-01-01T12:00"],
          "ids": ["a", "b", "a"],
          "freq": "D", "mode": "grouper_and_id", "order": "grouper_first", "api": "df", "sort": True}),
        ("Series.groupby with Grouper(level=0, freq=D) and id", True,
         {"times": ["2000-01-01T00:00", "2000-01-01T09:00", "2000-01-01T18:00",
                    "2000-01-02T03:00", "2000-01-02T12:00", "2000-01-02T21:00"],
          "ids": ["a", "b", "a", "b", "a", "b"],
          "freq": "D", "mode": "level_and_id", "order": "grouper_first", "api": "series", "sort": True}),
        ("Grouper without freq groups exact timestamps", False,
         {"times": ["2000-01-01T00:00", "2000-01-01T00:00",
                    "2000-01-01T09:00", "2000-01-01T09:00"],
          "ids": ["a", "b", "a", "a"],
          "freq": None, "mode": "no_freq", "order": "grouper_first", "api": "df", "sort": True}),
        ("Grouper plus id, one row per bin", False,
         {"times": ["2000-01-01T00:00", "2000-01-02T00:00", "2000-01-03T00:00"],
          "ids": ["a", "b", "a"],
          "freq": "D", "mode": "grouper_and_id", "order": "grouper_first", "api": "df", "sort": True}),
        ("precomputed daily bins plus id, no Grouper", False,
         {"times": ["2000-01-01T00:00", "2000-01-01T09:00", "2000-01-01T18:00",
                    "2000-01-02T03:00", "2000-01-02T12:00", "2000-01-02T21:00"],
          "ids": ["a", "b", "a", "b", "a", "b"],
          "freq": "D", "mode": "plain_bins", "order": "grouper_first", "api": "df", "sort": True}),
    ]


def _bin_dt(t, freq):
    if freq == "D":
        return datetime.datetime(t.year, t.month, t.day)
    if freq == "12H":
        return datetime.datetime(t.year, t.month, t.day, (t.hour // 12) * 12)
    if freq == "1H":
        return datetime.datetime(t.year, t.month, t.day, t.hour)
    raise ValueError(freq)


def observed(p):
    import pandas as pd

    df = pd.DataFrame({"id": p["ids"], "b": pd.to_datetime(p["times"])})
    sort = p.get("sort", True)
    order = p.get("order", "grouper_first")
    mode = p["mode"]
    api = p.get("api", "df")

    if mode == "plain_bins":
        df["bin"] = df["b"].dt.floor(p["freq"])
        keys = ["bin", "id"] if order == "grouper_first" else ["id", "bin"]
        g = df.groupby(keys, sort=sort)
    elif mode == "no_freq":
        gr = pd.Grouper(key="b")
        keys = [gr, "id"] if order == "grouper_first" else ["id", gr]
        g = df.groupby(keys, sort=sort)
    elif mode == "level_and_id":
        df_idx = df.set_index("b")
        gr = pd.Grouper(level=0, freq=p["freq"])
        if api == "series":
            s = df_idx["id"]
            keys = [gr, s] if order == "grouper_first" else [s, gr]
            g = s.groupby(keys, sort=sort)
        else:
            keys = [gr, "id"] if order == "grouper_first" else ["id", gr]
            g = df_idx.groupby(keys, sort=sort)
    else:
        gr = pd.Grouper(key="b", freq=p["freq"])
        keys = [gr, "id"] if order == "grouper_first" else ["id", gr]
        g = df.groupby(keys, sort=sort)

    result = []
    for k, rows in g.groups.items():
        if order == "id_first":
            other, stamp = k
        else:
            stamp, other = k
        if mode == "level_and_id":
            rlist = sorted(x.isoformat() for x in rows)
        else:
            rlist = sorted(int(i) for i in rows)
        result.append([stamp.isoformat(), str(other), rlist])
    return sorted(result)


def expected(p):
    groups = {}
    mode = p["mode"]
    for row, (text, ident) in enumerate(zip(p["times"], p["ids"])):
        t = datetime.datetime.fromisoformat(text)
        label = t.isoformat() if mode == "no_freq" else _bin_dt(t, p["freq"]).isoformat()
        val = t.isoformat() if mode == "level_and_id" else row
        groups.setdefault((label, str(ident)), []).append(val)

    return sorted([[label, ident, sorted(rows)] for (label, ident), rows in groups.items()])
