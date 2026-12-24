import random


FUNCS = ["mean", "sum", "min", "max", "count", "median"]


def sample(rng: random.Random):
    n_groups = rng.choice([1, 2, 2, 3])
    n_rows = rng.randint(2, 7)
    group_names = ["g" + str(i) for i in range(n_groups)]
    cats = [rng.choice(group_names) for _ in range(n_rows)]
    # Distinct values make accidental agreement rare when rows swap timestamps.
    nums = [float(i + 1) * 3.0 + rng.choice([0.0, 1.0, 2.0]) for i in range(n_rows)]
    months = [rng.randint(1, 5) for _ in range(n_rows)]
    days = [rng.randint(1, 25) for _ in range(n_rows)]
    if rng.random() < 0.35:
        order = sorted(range(n_rows), key=lambda i: (months[i], days[i]))
        months = [months[i] for i in order]
        days = [days[i] for i in order]
    dates = ["2020-{:02d}-{:02d}".format(m, d) for m, d in zip(months, days)]
    return {
        "cat": cats,
        "num": nums,
        "date": dates,
        "on": rng.choice([True, True, False]),
        "api": rng.choice(["dict_agg", "col_method", "col_agg", "df_method"]),
        "func": rng.choice(FUNCS),
        "freq": "MS",
    }


def applies(p):
    if not p["on"] or p["api"] == "df_method":
        return False
    dates = p["date"]
    return any(dates[i] > dates[i + 1] for i in range(len(dates) - 1))


def workaround(p):
    import pandas as pd

    df = pd.DataFrame({
        "cat": p["cat"],
        "num": p["num"],
        "date": pd.to_datetime(p["date"]),
    }).sort_values("date", kind="mergesort").reset_index(drop=True)
    rs = df.groupby("cat").resample(p["freq"], on="date")
    api, func = p["api"], p["func"]
    if api == "dict_agg":
        out = rs.agg({"num": func})["num"]
    elif api == "col_method":
        out = getattr(rs["num"], func)()
    elif api == "col_agg":
        out = rs["num"].agg(func)
    else:
        out = getattr(rs, func)()["num"]
    return [
        [str(key[0]), key[1].strftime("%Y-%m"), None if v != v else float(v)]
        for key, v in out.items()
    ]
