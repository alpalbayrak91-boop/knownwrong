import random


def sample(rng: random.Random):
    api = rng.choice(["series", "dataframe"])
    dtype = rng.choice(["string", "string", "object", "int64"])
    deep = rng.choice([True, True, False])
    n = rng.choice([0, 1, 2, 4, 6])
    if dtype == "int64":
        values = [rng.randint(-100, 100) for _ in range(n)]
    else:
        pool = ["", "a", "alpha", "hello world", None]
        values = [rng.choice(pool) for _ in range(n)]
    return {"api": api, "values": values, "dtype": dtype, "deep": deep}


def applies(p):
    return bool(
        p["deep"]
        and p["dtype"] == "string"
        and len(p["values"]) > 0
    )


def workaround(p):
    import pandas as pd

    api = p.get("api", "series")
    s = pd.Series(p["values"], dtype=p["dtype"])
    s_meas = s.astype("object") if p["dtype"] == "string" else s
    if api == "series":
        shallow = s.memory_usage(index=False, deep=False)
        measured = s_meas.memory_usage(index=False, deep=p["deep"])
    elif api == "dataframe":
        df = pd.DataFrame({"a": s})
        df_meas = pd.DataFrame({"a": s_meas})
        shallow = df.memory_usage(index=False, deep=False)["a"]
        measured = df_meas.memory_usage(index=False, deep=p["deep"])["a"]
    else:
        raise ValueError(api)
    return bool(measured > shallow)
