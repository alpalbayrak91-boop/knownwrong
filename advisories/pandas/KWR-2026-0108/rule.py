import random


def _is_missing(x):
    return x is None or (isinstance(x, float) and x != x)


def _same(a, b):
    if _is_missing(a) and _is_missing(b):
        return True
    if _is_missing(a) or _is_missing(b):
        return False
    return a == b


def sample(rng: random.Random):
    n_levels = rng.choice([2, 2, 2, 3])
    level_types = [rng.choice(["str", "float"]) for _ in range(n_levels)]

    def draw_val(t, pool_size, allow_missing):
        if allow_missing and rng.random() < 0.35:
            return float("nan") if t == "float" else None
        if t == "str":
            return rng.choice(["A", "B", "C", "D", "E", "Z"][:pool_size])
        return float(rng.randint(1, pool_size))

    n_idx = rng.randint(1, 5)
    index = []
    for _ in range(n_idx * 4):
        if len(index) >= n_idx:
            break
        tup = tuple(draw_val(t, 4, True) for t in level_types)
        if not any(all(_same(a, b) for a, b in zip(e, tup)) for e in index):
            index.append(tup)

    n_qry = rng.randint(1, 4)
    query = []
    for _ in range(n_qry):
        if rng.random() < 0.3:
            query.append(rng.choice(index))
        else:
            query.append(tuple(draw_val(t, 6, True) for t in level_types))

    return {"index": index, "query": query}


def applies(p):
    index, query = p["index"], p["query"]
    nlevels = len(index[0])
    level_vals = []
    for lvl in range(nlevels):
        vals = [e[lvl] for e in index if not _is_missing(e[lvl])]
        level_vals.append(vals)

    for key in query:
        if any(all(_same(a, b) for a, b in zip(entry, key)) for entry in index):
            continue
        for entry in index:
            if all(
                _same(e, q) or (_is_missing(e) and not _is_missing(q) and all(not _same(v, q) for v in level_vals[lvl]))
                for lvl, (e, q) in enumerate(zip(entry, key))
            ):
                return True
    return False


def workaround(p):
    import pandas as pd

    sentinel = "__KW_MISSING__"

    def norm(v):
        if _is_missing(v):
            return sentinel
        if isinstance(v, (int, float)) and not isinstance(v, bool):
            return float(v)
        return v

    def replace(tuples):
        return [tuple(norm(v) for v in t) for t in tuples]

    index = pd.MultiIndex.from_tuples(replace(p["index"]))
    query = pd.MultiIndex.from_tuples(replace(p["query"]))
    return [int(v) for v in index.get_indexer(query)]
