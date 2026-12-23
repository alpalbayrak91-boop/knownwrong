"""pandas: groupby([Grouper(key=datetime, freq=...), other_key]).groups is truncated."""
import datetime


def cases():
    return [
        ("two daily bins, six rows", True,
         {"times": ["2000-01-01T00:00", "2000-01-01T09:00", "2000-01-01T18:00",
                    "2000-01-02T03:00", "2000-01-02T12:00", "2000-01-02T21:00"],
          "ids": ["a", "b", "a", "b", "a", "b"],
          "freq": "D", "mode": "grouper_and_id"}),
        ("two daily bins, four rows", True,
         {"times": ["2000-01-01T00:00", "2000-01-01T12:00",
                    "2000-01-02T00:00", "2000-01-02T12:00"],
          "ids": ["x", "y", "x", "y"],
          "freq": "D", "mode": "grouper_and_id"}),
        ("several ids in a single daily bin", True,
         {"times": ["2000-01-01T00:00", "2000-01-01T06:00", "2000-01-01T12:00"],
          "ids": ["a", "b", "a"],
          "freq": "D", "mode": "grouper_and_id"}),
        ("Grouper without freq groups exact timestamps", False,
         {"times": ["2000-01-01T00:00", "2000-01-01T00:00",
                    "2000-01-01T09:00", "2000-01-01T09:00"],
          "ids": ["a", "b", "a", "a"],
          "freq": None, "mode": "no_freq"}),
        ("Grouper plus id, but exactly one row per bin", False,
         {"times": ["2000-01-01T00:00", "2000-01-02T00:00", "2000-01-03T00:00"],
          "ids": ["a", "b", "a"],
          "freq": "D", "mode": "grouper_and_id"}),
        ("precomputed daily bins plus id, no Grouper", False,
         {"times": ["2000-01-01T00:00", "2000-01-01T09:00", "2000-01-01T18:00",
                    "2000-01-02T03:00", "2000-01-02T12:00", "2000-01-02T21:00"],
          "ids": ["a", "b", "a", "b", "a", "b"],
          "freq": "D", "mode": "plain_bins"}),
    ]


def observed(p):
    import pandas as pd

    df = pd.DataFrame({"id": p["ids"], "b": pd.to_datetime(p["times"])})
    if p["mode"] == "plain_bins":
        df["bin"] = df["b"].dt.floor(p["freq"])
        g = df.groupby(["bin", "id"])
    elif p["mode"] == "no_freq":
        g = df.groupby([pd.Grouper(key="b"), "id"])
    else:
        g = df.groupby([pd.Grouper(key="b", freq=p["freq"]), "id"])

    result = []
    for (stamp, other), rows in g.groups.items():
        result.append([
            stamp.isoformat(),
            str(other),
            sorted(int(i) for i in rows),
        ])
    return sorted(result)


def expected(p):
    # With freq="D", Grouper's documented default label="left" labels each bin
    # by its left edge: that calendar day's midnight. Without freq, Grouper uses
    # the exact timestamp values. .groups must map every key to all its row labels.
    groups = {}
    for row, (text, ident) in enumerate(zip(p["times"], p["ids"])):
        t = datetime.datetime.fromisoformat(text)
        if p["mode"] == "no_freq":
            label = t.isoformat()
        else:
            label = datetime.datetime(t.year, t.month, t.day).isoformat()
        groups.setdefault((label, ident), []).append(row)

    return sorted(
        [[label, ident, rows] for (label, ident), rows in groups.items()]
    )
