import random


def sample(rng: random.Random):
    ncols = rng.randint(1, 4)
    nrows = rng.randint(1, 3)
    col_mode = rng.choice(["range", "str", "str", "int_custom"])
    if col_mode == "range":
        cols = list(range(ncols))
    elif col_mode == "int_custom":
        cols = [rng.choice([-2, 0, 2, 5, 8]) for _ in range(ncols)]
        if rng.random() < 0.45:
            cols.sort(reverse=rng.random() < 0.5)
    else:
        pool = ["a", "b", "c", "d", "e"]
        cols = rng.sample(pool, ncols)
        if rng.random() < 0.45:
            cols.sort(reverse=rng.random() < 0.5)
    if rng.random() < 0.3:
        idx = list(range(nrows))
    else:
        idx = [f"r{i}" for i in range(nrows)]
        if rng.random() < 0.5:
            rng.shuffle(idx)
    axis = rng.choice([1, "columns", 0])
    asc = rng.choice([True, False])
    ignore = rng.choice([True, True, False])
    return {"cols": cols, "idx": idx, "axis": axis, "asc": asc, "ignore": ignore}


def _is_monotonic(seq, asc):
    if len(seq) <= 1:
        return True
    if asc:
        return all(seq[i] <= seq[i + 1] for i in range(len(seq) - 1))
    return all(seq[i] >= seq[i + 1] for i in range(len(seq) - 1))


def applies(p):
    if p["axis"] not in (1, "columns"):
        return False
    if not p["ignore"]:
        return False
    cols = p["cols"]
    if not _is_monotonic(cols, p["asc"]):
        return False
    idx_is_default = (p["idx"] == list(range(len(p["idx"]))))
    cols_is_default = (cols == list(range(len(cols))))
    return not (idx_is_default and cols_is_default)


def workaround(p):
    import pandas as pd

    df = pd.DataFrame(
        [[r * 10 + c for c in range(len(p["cols"]))] for r in range(len(p["idx"]))],
        index=p["idx"],
        columns=p["cols"],
    )
    out = df.sort_index(axis=p["axis"], ascending=p["asc"], ignore_index=False)
    if p["ignore"]:
        if p["axis"] in (1, "columns"):
            out = out.set_axis(range(out.shape[1]), axis=1)
        else:
            out = out.set_axis(range(out.shape[0]), axis=0)
    return {"index": out.index.tolist(), "columns": out.columns.tolist()}
