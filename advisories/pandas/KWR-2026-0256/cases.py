"""pandas groupby().sum() on timedelta64 adds NaT as its int64 sentinel instead of skipping it."""


def cases():
    return [
        ("one NaT then 2s", True, {"groups": ["a", "a"], "secs": [None, 2]}),
        ("NaT in the middle", True, {"groups": ["a", "a", "a"], "secs": [1, None, 3]}),
        ("two groups, one with NaT", True, {"groups": ["a", "a", "b"], "secs": [None, 5, 4]}),
        ("no NaT at all", False, {"groups": ["a", "a"], "secs": [2, 3]}),
        ("valid zero where NaT was", False, {"groups": ["a", "a", "a"], "secs": [1, 0, 3]}),
        ("all valid, three rows and two groups", False, {"groups": ["a", "b", "b"], "secs": [1, 2, 4]}),
    ]


def observed(p):
    import pandas as pd
    df = pd.DataFrame({
        "id": p["groups"],
        "dt": [pd.NaT if s is None else pd.Timedelta(seconds=s) for s in p["secs"]],
    })
    out = df.groupby("id")["dt"].sum()
    # Whole seconds keep the valid results exact while still exposing the sentinel corruption.
    return {str(k): (None if pd.isna(v) else int(v.total_seconds())) for k, v in out.items()}


def expected(p):
    # groupby.sum documents that "NA values are skipped", so NaT contributes nothing and
    # each group's total is the sum of its valid durations. Every group here has a valid
    # duration, avoiding the separate version-dependent convention for an all-NaT group.
    totals = {}
    for group, seconds in zip(p["groups"], p["secs"]):
        if seconds is not None:
            totals[group] = totals.get(group, 0) + seconds
    return totals
