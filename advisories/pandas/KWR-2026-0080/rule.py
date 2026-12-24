import json
import random


def sample(rng: random.Random):
    api = rng.choice(["series_index", "series_values", "df_index", "df_column", "df_table", "int_index"])
    date_format = "iso" if api == "df_table" else rng.choice(["iso", "iso", "epoch"])
    n = rng.randint(1, 3)
    values = [rng.randint(-10, 50) for _ in range(n)]
    if api == "int_index":
        timestamps = list(range(10, 10 + n))
        return {"api": api, "timestamps": timestamps, "values": values, "tz": None, "date_format": date_format}

    # Avoid tz-aware series_values (separate 1.5.0 regression GH 65744)
    if api == "series_values":
        tz = None
    else:
        tz = rng.choice([None, None, "UTC"])

    base_hours = rng.sample(range(24), n)
    year = rng.choice([1970, 2020, 2021, 2026])
    month = rng.choice([1, 6, 12])
    day = rng.choice([1, 15, 28])
    frac = rng.choice(["", ".125", ".250", ".500"])
    timestamps = [f"{year:04d}-{month:02d}-{day:02d}T{h:02d}:00:00{frac}" for h in base_hours]
    if api in ("series_values", "df_column") and rng.random() < 0.3:
        if rng.random() < 0.5:
            timestamps = [None] * n
        else:
            timestamps[0] = None
    elif api in ("series_index", "df_index", "df_table") and rng.random() < 0.2:
        # At most one NaT in unique index orients
        timestamps[0] = None
    return {"api": api, "timestamps": timestamps, "values": values, "tz": tz, "date_format": date_format}


def applies(p):
    if p["api"] == "int_index":
        return False
    if p["api"] != "df_table" and p["date_format"] != "iso":
        return False
    if p["tz"] is not None:
        return False
    return any(t is not None for t in p["timestamps"])


def workaround(p):
    import pandas as pd

    api = p["api"]
    if api == "int_index":
        return pd.Series(p["values"], index=pd.Index(p["timestamps"])).to_json(date_format=p["date_format"])

    dt = pd.to_datetime(p["timestamps"])
    if p["tz"] is not None:
        dt = dt.tz_localize(p["tz"])
    if (p["date_format"] == "iso" or api == "df_table") and p["tz"] is None:
        if api in ("series_index", "df_index"):
            idx_fmt = pd.Index(
                ["null" if pd.isna(t) else t.strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] for t in dt],
                dtype=object,
            )
            if api == "series_index":
                return pd.Series(p["values"], index=idx_fmt).to_json(date_format="iso", orient="index")
            return pd.DataFrame({"a": p["values"]}, index=idx_fmt).to_json(date_format="iso", orient="index")
        if api == "df_table":
            idx_fmt = pd.Index(
                [None if pd.isna(t) else t.strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] for t in dt],
                dtype=object,
            )
            raw = pd.DataFrame({"a": p["values"]}, index=idx_fmt).to_json(orient="table")
            return json.dumps(json.loads(raw)["data"], separators=(",", ":"))
        s_fmt = pd.Series(
            [None if pd.isna(t) else t.strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] for t in dt],
            dtype=object,
        )
        if api == "series_values":
            return s_fmt.to_json(date_format="iso", orient="values")
        if api == "df_column":
            return pd.DataFrame({"t": s_fmt, "a": p["values"]}).to_json(date_format="iso", orient="records")

    if api == "series_index":
        return pd.Series(p["values"], index=dt).to_json(date_format=p["date_format"], orient="index")
    if api == "series_values":
        return pd.Series(dt).to_json(date_format=p["date_format"], orient="values")
    if api == "df_index":
        return pd.DataFrame({"a": p["values"]}, index=dt).to_json(date_format=p["date_format"], orient="index")
    if api == "df_column":
        return pd.DataFrame({"t": dt, "a": p["values"]}).to_json(date_format=p["date_format"], orient="records")
    if api == "df_table":
        raw = pd.DataFrame({"a": p["values"]}, index=dt).to_json(orient="table")
        return json.dumps(json.loads(raw)["data"], separators=(",", ":"))
    raise ValueError(api)
