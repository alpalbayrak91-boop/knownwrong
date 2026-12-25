"""Executable condition and workaround for KWR-2026-0028."""


def sample(rng):
    api = rng.choice([
        "df.to_xarray",
        "ds.from_dataframe",
        "s.to_xarray",
        "da.from_series",
    ])
    n_levels = rng.choice([2, 3])
    use_int = rng.choice([True, False])
    want_unsorted = rng.choice([True, False])

    levels = []
    for axis in range(n_levels):
        size = rng.choice([2, 3]) if axis < 2 else rng.choice([1, 2])
        if use_int:
            base = sorted(rng.sample(range(0, 50), size))
        else:
            pool = ["a", "b", "c", "d", "e", "f"]
            base = sorted(rng.sample(pool, size))
        levels.append(base)

    all_tuples = [()]
    for lev in levels:
        all_tuples = [t + (i,) for t in all_tuples for i in range(len(lev))]

    if len(all_tuples) > 2 and rng.random() < 0.5:
        k = rng.randint(2, min(len(all_tuples) - 1, 6))
        chosen = rng.sample(all_tuples, k)
    else:
        chosen = list(all_tuples[:6]) if len(all_tuples) > 6 else list(all_tuples)
        rng.shuffle(chosen)

    if want_unsorted:
        candidates = [
            ax for ax in range(n_levels)
            if len(set(t[ax] for t in chosen)) >= 2
        ]
        if candidates:
            target_ax = rng.choice(candidates)
            used_idx = sorted(set(t[target_ax] for t in chosen))
            i0, i1 = used_idx[0], used_idx[-1]
            levels[target_ax][i0], levels[target_ax][i1] = (
                levels[target_ax][i1],
                levels[target_ax][i0],
            )
    else:
        if rng.random() < 0.3:
            ax = rng.randrange(n_levels)
            extra = -1 if use_int else "z"
            if extra not in levels[ax]:
                levels[ax].insert(0, extra)
                chosen = [
                    tuple(
                        t[a] + (1 if a == ax else 0)
                        for a in range(n_levels)
                    )
                    for t in chosen
                ]

    codes = [[t[ax] for t in chosen] for ax in range(n_levels)]
    n_rows = len(chosen)
    n_cols = 1 if api in ("s.to_xarray", "da.from_series") else rng.choice([1, 2])
    if rng.random() < 0.15:
        flat_vals = [rng.randint(-20, 20) for _ in range(n_rows * n_cols)]
    else:
        flat_vals = rng.sample(range(1, 5000), n_rows * n_cols)
    values = [
        flat_vals[r * n_cols:(r + 1) * n_cols]
        for r in range(n_rows)
    ]
    all_queries = [
        [levels[ax][codes[ax][r]] for ax in range(n_levels)]
        for r in range(n_rows)
    ]
    if n_rows >= 3 and rng.random() < 0.25:
        queries = rng.sample(all_queries, rng.randint(2, n_rows))
    else:
        queries = all_queries
    return {
        "api": api,
        "levels": levels,
        "codes": codes,
        "values": values,
        "queries": queries,
    }


def applies(p):
    levels = p["levels"]
    codes = p["codes"]
    if len(levels) < 2:
        return False
    for axis in range(len(levels)):
        seen = []
        seen_set = set()
        for c in codes[axis]:
            if c >= 0 and c not in seen_set:
                seen_set.add(c)
                seen.append(c)
        if len(seen) < len(levels[axis]):
            effective = [levels[axis][c] for c in seen]
        else:
            effective = list(levels[axis])
        if effective != sorted(effective):
            return True
    return False


def workaround(p):
    import pandas as pd
    import xarray as xr

    api = p.get("api", "df.to_xarray")
    names = ["lev%d" % i for i in range(len(p["levels"]))]
    raw_index = pd.MultiIndex(levels=p["levels"], codes=p["codes"], names=names)
    index = pd.MultiIndex.from_tuples(raw_index.tolist(), names=names)

    if api in ("s.to_xarray", "da.from_series"):
        series = pd.Series([row[0] for row in p["values"]], index=index)
        if api == "s.to_xarray":
            da = series.to_xarray()
        else:
            da = xr.DataArray.from_series(series)
        result = []
        for query in p["queries"]:
            selection = dict(zip(names, query))
            val = da.sel(selection).values.item()
            result.append(None if val != val else int(val))
        return result

    columns = ["C%d" % i for i in range(len(p["values"][0]))]
    frame = pd.DataFrame(p["values"], index=index, columns=columns)
    if api == "df.to_xarray":
        dataset = frame.to_xarray()
    else:
        dataset = xr.Dataset.from_dataframe(frame)

    result = []
    for query in p["queries"]:
        selection = dict(zip(names, query))
        row_out = []
        for column in columns:
            val = dataset[column].sel(selection).values.item()
            row_out.append(None if val != val else int(val))
        result.append(row_out)
    return result
