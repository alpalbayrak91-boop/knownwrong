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
    kind = rng.choice(["float_nan", "obj_none"])
    miss = float("nan") if kind == "float_nan" else None
    pool_a = ["A", "B", "C", "D"]
    pool_b = [1.0, 2.0, 3.0, 4.0] if kind == "float_nan" else ["w", "x", "y", "z"]

    n_idx = rng.randint(1, 4)
    index = []
    while len(index) < n_idx:
        a = rng.choice(pool_a) if rng.random() < 0.8 else (miss if kind == "obj_none" else rng.choice(pool_a))
        b = miss if rng.random() < 0.4 else rng.choice(pool_b)
        tup = (a, b)
        if not any(len(e) == 2 and _same(e[0], tup[0]) and _same(e[1], tup[1]) for e in index):
            index.append(tup)

    n_qry = rng.randint(1, 3)
    query = []
    for _ in range(n_qry):
        a = rng.choice(pool_a + ["Z"]) if rng.random() < 0.85 else (miss if kind == "obj_none" else rng.choice(pool_a))
        b = miss if rng.random() < 0.2 else rng.choice(pool_b + ([9.0] if kind == "float_nan" else ["q"]))
        query.append((a, b))

    return {"index": index, "query": query}


def applies(p):
    index, query = p["index"], p["query"]
    nlevels = len(index[0])
    # Collect non-missing values present in each level of the index.
    level_vals = []
    for lvl in range(nlevels):
        vals = [e[lvl] for e in index if not _is_missing(e[lvl])]
        level_vals.append(vals)

    for key in query:
        # Exact match exists -> get_indexer finds it correctly.
        if any(all(_same(a, b) for a, b in zip(entry, key)) for entry in index):
            continue
        # Absent query tuple triggers when some index entry matches in every level
        # OR is missing in that level while the query value is absent from that entire level.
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
    def replace(tuples):
        out = []
        for t in tuples:
            out.append(tuple(sentinel if _is_missing(v) else str(v) for v in t))
        return out

    index = pd.MultiIndex.from_tuples(replace(p["index"]))
    query = pd.MultiIndex.from_tuples(replace(p["query"]))
    return [int(v) for v in index.get_indexer(query)]
