"""Executable condition and workaround for KWR-2026-0316."""


def sample(rng):
    api = rng.choice(["da", "ds"])
    sparse = rng.random() < 0.8
    n_levels = rng.choice([2, 3])
    use_str = rng.choice([True, False])

    if use_str:
        l0 = sorted(rng.sample(["a", "b", "c", "d", "e"], rng.choice([2, 3, 4])))
        l1 = sorted(rng.sample(["p", "q", "r", "s"], rng.choice([2, 3])))
        levels = [l0, l1]
        if n_levels == 3:
            levels.append(sorted(rng.sample(["x", "y", "z"], rng.choice([1, 2]))))
    else:
        l0 = sorted(rng.sample(range(0, 10), rng.choice([2, 3, 4])))
        l1 = sorted(rng.sample(range(0, 10), rng.choice([2, 3])))
        levels = [l0, l1]
        if n_levels == 3:
            levels.append(sorted(rng.sample(range(0, 10), rng.choice([1, 2]))))

    all_pairs = [()]
    for lev in levels:
        all_pairs = [t + (x,) for t in all_pairs for x in lev]

    if len(all_pairs) > 3 and rng.random() < 0.5:
        k = rng.randint(3, min(len(all_pairs) - 1, 9))
        pairs = sorted(rng.sample(all_pairs, k))
    else:
        pairs = list(all_pairs[:9]) if len(all_pairs) > 9 else list(all_pairs)

    order_kind = rng.choice(["sorted", "swap_inner", "reverse", "shuffle"])
    if order_kind == "reverse":
        pairs = pairs[::-1]
    elif order_kind == "shuffle":
        rng.shuffle(pairs)
    elif order_kind == "swap_inner":
        for i in range(len(pairs) - 1):
            if pairs[i][0] == pairs[i + 1][0]:
                pairs[i], pairs[i + 1] = pairs[i + 1], pairs[i]
                break

    if rng.random() < 0.35:
        values = [float(rng.choice([-5, -3, -1, 1, 2, 4, 7])) for _ in range(len(pairs))]
    else:
        values = [float(2 ** i) for i in range(len(pairs))]
    return {
        "api": api,
        "sparse": sparse,
        "pairs": [list(t) for t in pairs],
        "values": values,
    }


def applies(p):
    if not p["sparse"]:
        return False
    first = [pair[0] for pair in p["pairs"]]
    return any(first[i] > first[i + 1] for i in range(len(first) - 1))


def workaround(p):
    import pandas as pd
    import xarray as xr

    pairs = [tuple(x) for x in p["pairs"]]
    n_levels = len(pairs[0])
    names = ["lev%d" % i for i in range(n_levels)]
    index = pd.MultiIndex.from_tuples(pairs, names=names)

    if p.get("api", "da") == "ds":
        frame = pd.DataFrame({"v": p["values"]}, index=index, dtype="float64")
        frame = frame.sort_index()
        arr = xr.Dataset.from_dataframe(frame, sparse=p["sparse"])["v"]
    else:
        series = pd.Series(p["values"], index=index, dtype="float64")
        series = series.sort_index()
        arr = xr.DataArray.from_series(series, sparse=p["sparse"])

    n0 = len(arr.coords[names[0]])
    totals = []
    for i in range(n0):
        value = arr.isel({names[0]: i}).sum().data
        if hasattr(value, "todense"):
            value = value.todense()
        if hasattr(value, "item"):
            value = value.item()
        totals.append(float(value))
    return totals
