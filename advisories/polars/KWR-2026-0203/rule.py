import random


def sample(rng: random.Random):
    size_kind = rng.choice(["empty", "one", "small", "medium", "medium", "large"])
    if size_kind == "empty":
        n = 0
    elif size_kind == "one":
        n = 1
    elif size_kind == "small":
        n = 2
    elif size_kind == "large":
        n = rng.randint(9, 15)
    else:
        n = rng.randint(3, 8)
    dtype = rng.choice(["int", "float", "str", "neg_int", "dups"])
    if n == 0:
        a = []
    elif dtype == "int":
        a = [rng.randint(-100, 100) for _ in range(n)]
    elif dtype == "neg_int":
        a = [rng.randint(-1000, -1) for _ in range(n)]
    elif dtype == "dups":
        pool = [rng.randint(-10, 10) for _ in range(rng.randint(1, 3))]
        a = [rng.choice(pool) for _ in range(n)]
    elif dtype == "float":
        a = [round(rng.uniform(-10.0, 10.0), 1) for _ in range(n)]
    else:
        a = [rng.choice(["a", "b", "c", "d", "e", "f"]) for _ in range(n)]
    if n > 0 and rng.random() < 0.06:
        a = [a[0]] * n
    b = [rng.randint(-20, 20) for _ in range(n)]
    if n == 0:
        k = 0
    elif n == 1:
        k = rng.choice([0, 1, 2])
    else:
        k = rng.choice([0, 1, rng.randint(1, n - 1), rng.randint(1, n - 1), rng.randint(1, n - 1), n, n + 1])
    return {
        "op": rng.choice(["df_top_k", "df_bottom_k", "lf_top_k", "lf_bottom_k", "lf_sort_head"]),
        "a": a,
        "b": b,
        "k": k,
        "presort": rng.choice(["none", "asc", "desc", "set_sorted"]),
        "reverse": rng.choice([True, False]),
        "by_two": rng.random() < 0.12,
    }


def applies(p):
    if p["presort"] == "none" or p["by_two"]:
        return False
    if not (0 < p["k"] < len(p["a"])):
        return False
    op = p["op"]
    wants_largest = p["reverse"] if op in ("df_bottom_k", "lf_bottom_k") else not p["reverse"]
    if not wants_largest:
        return False
    return len(set(p["a"])) > 1


def workaround(p):
    import polars as pl

    df = pl.DataFrame({"a": p["a"], "b": p["b"]})
    if p["presort"] == "asc":
        df = df.sort("a", descending=False)
    elif p["presort"] == "desc":
        df = df.sort("a", descending=True)
    elif p["presort"] == "set_sorted":
        df = df.sort("a", descending=False).set_sorted("a")
    by = ["a", "b"] if p["by_two"] else "a"
    op = p["op"]
    wants_largest = p["reverse"] if op in ("df_bottom_k", "lf_bottom_k") else not p["reverse"]
    out = df.sort(by, descending=wants_largest).head(p["k"])
    return sorted(out["a"].to_list())
