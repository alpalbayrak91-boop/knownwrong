"""Multi-key groupby(observed=False) with a categorical key containing NaN
assigns the NaN row to an unrelated group, corrupting the aggregate."""


def cases():
    return [
        ("two keys, NaN in categorical, observed=False", True,
         {"dates": ["d1", "d1", "d2", "d2", "d2"],
          "sector": [1, 2, 1, 2, None],
          "metric": [10.0, 5.0, 12.0, 20.0, 8.0],
          "categories": [1, 2],
          "observed": False}),
        ("three keys, NaN in categorical, observed=False", True,
         {"dates": ["d1", "d1", "d2", "d2", "d2"],
          "sector": [1, 2, 1, 2, None],
          "metric": [10.0, 5.0, 12.0, 20.0, 8.0],
          "categories": [1, 2],
          "observed": False,
          "extra": ["x", "x", "x", "x", "x"]}),
        ("NaN in first categorical key, observed=False", True,
         {"dates": ["d1", "d1", "d2", "d2", "d2"],
          "sector": [1, 2, 1, 2, None],
          "metric": [10.0, 5.0, 12.0, 20.0, 8.0],
          "categories": [1, 2],
          "observed": False,
          "nan_first": True}),
        ("same data, observed=True", False,
         {"dates": ["d1", "d1", "d2", "d2", "d2"],
          "sector": [1, 2, 1, 2, None],
          "metric": [10.0, 5.0, 12.0, 20.0, 8.0],
          "categories": [1, 2],
          "observed": True}),
        ("no NaN in categorical key, observed=False", False,
         {"dates": ["d1", "d1", "d2", "d2", "d2"],
          "sector": [1, 2, 1, 2, 1],
          "metric": [10.0, 5.0, 12.0, 20.0, 8.0],
          "categories": [1, 2],
          "observed": False}),
        ("single key, NaN in categorical, observed=False", False,
         {"dates": ["d1", "d1", "d2", "d2", "d2"],
          "sector": [1, 2, 1, 2, None],
          "metric": [10.0, 5.0, 12.0, 20.0, 8.0],
          "categories": [1, 2],
          "observed": False,
          "single_key": True}),
    ]


def observed(p):
    import pandas as pd

    data = {"metric": p["metric"]}
    if p.get("single_key"):
        data["sector"] = pd.Categorical(p["sector"], categories=p["categories"])
        keys = ["sector"]
    elif p.get("nan_first"):
        data["sector"] = pd.Categorical(p["sector"], categories=p["categories"])
        data["dates"] = p["dates"]
        keys = ["sector", "dates"]
    else:
        data["dates"] = p["dates"]
        data["sector"] = pd.Categorical(p["sector"], categories=p["categories"])
        keys = ["dates", "sector"]
        if "extra" in p:
            data["extra"] = p["extra"]
            keys = ["dates", "sector", "extra"]

    df = pd.DataFrame(data)
    out = df.groupby(keys, observed=p["observed"])["metric"].sum()
    return [[str(k), float(v)] for k, v in out.items()]


def expected(p):
    # The pandas groupby guide states: "If there are any NaN or NaT values in
    # the grouping key, these will be automatically excluded." Thus the NaN
    # row contributes to no category group, and sum() has no separate NaN group.
    # observed=False still lists declared category combinations, using 0.0 for
    # combinations without rows; observed=True omits combinations without rows.
    if p.get("single_key"):
        keys = ["sector"]
    elif p.get("nan_first"):
        keys = ["sector", "dates"]
    else:
        keys = ["dates", "sector"]
        if "extra" in p:
            keys = ["dates", "sector", "extra"]

    rows = []
    for i in range(len(p["metric"])):
        row = {
            "dates": p["dates"][i],
            "sector": p["sector"][i],
            "metric": p["metric"][i],
        }
        if "extra" in p:
            row["extra"] = p["extra"][i]
        rows.append(row)

    def key_values(name):
        if name == "sector":
            return list(p["categories"])
        seen = []
        for row in rows:
            if row[name] not in seen:
                seen.append(row[name])
        return seen

    import itertools

    combos = itertools.product(*[key_values(key) for key in keys])
    result = []
    for combo in combos:
        total = 0.0
        count = 0
        for row in rows:
            if any(row[key] != value for key, value in zip(keys, combo)):
                continue
            total += row["metric"]
            count += 1
        if p["observed"] and count == 0:
            continue
        label = combo[0] if len(combo) == 1 else combo
        result.append([str(label), total])
    return result


def same(a, b):
    # Group order is immaterial here; compare sums by their group labels.
    da = {key: value for key, value in a}
    db = {key: value for key, value in b}
    if set(da) != set(db):
        return False
    return all(abs(da[key] - db[key]) < 1e-9 for key in da)
