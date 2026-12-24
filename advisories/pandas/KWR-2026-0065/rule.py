import random


def sample(rng: random.Random):
    op = rng.choice(["min", "max"])
    tz = rng.choice(["UTC", "US/Eastern", "Europe/Berlin", "Asia/Tokyo", None])
    nrows = rng.randint(1, 4)
    ncols = rng.randint(1, 4)
    dates = ["2020-01-01", "2020-01-02", "2020-01-03", "2020-01-04", "2020-01-05"]
    rows = [[rng.choice(dates) for _ in range(ncols)] for _ in range(nrows)]
    for i in range(nrows):
        if rng.random() < 0.5:
            kind = rng.choice(["lead", "mid", "last", "lead_and_last", "all"])
            if kind == "lead":
                rows[i][0] = "NaT"
            elif kind == "mid" and ncols >= 3:
                rows[i][rng.randrange(1, ncols - 1)] = "NaT"
            elif kind == "last":
                rows[i][-1] = "NaT"
            elif kind == "lead_and_last" and ncols >= 3:
                rows[i][0] = "NaT"
                rows[i][-1] = "NaT"
            elif kind == "all":
                rows[i] = ["NaT"] * ncols
    return {"op": op, "rows": rows, "tz": tz, "skipna": False}


def _has_nat_with_valid_last(row):
    return "NaT" in row and row[-1] != "NaT"


def applies(p):
    if p["tz"] is None or p["skipna"]:
        return False
    return any(_has_nat_with_valid_last(row) for row in p["rows"])


def workaround(p):
    import datetime
    import pandas as pd

    def parse(s):
        return None if s == "NaT" else datetime.datetime.strptime(s, "%Y-%m-%d")

    rows = [[parse(v) for v in r] for r in p["rows"]]
    df = pd.DataFrame(rows, columns=["c%d" % (i + 1) for i in range(len(rows[0]))])
    if p["tz"] is not None:
        for c in df.columns:
            df[c] = pd.to_datetime(df[c]).dt.tz_localize(p["tz"])
        naive = df.apply(lambda s: s.dt.tz_convert("UTC").dt.tz_localize(None))
        res = getattr(naive, p["op"])(axis=1, skipna=p["skipna"]).dt.tz_localize("UTC").dt.tz_convert(p["tz"])
    else:
        for c in df.columns:
            df[c] = pd.to_datetime(df[c])
        res = getattr(df, p["op"])(axis=1, skipna=p["skipna"])
    return [("NaT" if pd.isna(v) else v.isoformat()) for v in res]
