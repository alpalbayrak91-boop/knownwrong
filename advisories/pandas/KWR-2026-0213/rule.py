import random


def _make_idx(rng, pool, allow_dup):
    n = rng.randint(2, 4)
    if allow_dup and rng.random() < 0.5:
        vals = [rng.choice(pool) for _ in range(n)]
    else:
        vals = rng.sample(pool, k=min(n, len(pool)))
    return vals


def sample(rng: random.Random):
    kind = rng.choice(["frame", "frame", "series"])
    use_str = rng.random() < 0.4
    pool = ["a", "b", "c", "d"] if use_str else [0, 1, 2, 3]
    allow_dup = rng.random() < 0.4
    n_others = rng.choice([1, 1, 2])
    a_idx = _make_idx(rng, pool, allow_dup)
    o_idxs = [_make_idx(rng, pool, allow_dup) for _ in range(n_others)]

    all_unique = all(len(set(idx)) == len(idx) for idx in [a_idx] + o_idxs)
    if all_unique:
        # how='right' on unique indexes raises ValueError in pandas 2.3.3
        how = rng.choice(["outer", "left", "inner"])
    else:
        how = rng.choice(["outer", "left", "right", "inner"])
    sort = rng.choice([False, True])

    return {
        "how": how,
        "sort": sort,
        "kind": kind,
        "a": {"index": a_idx, "cols": ["c0"]},
        "others": [{"index": idx, "cols": [f"c{i+1}"]} for i, idx in enumerate(o_idxs)],
    }


def _first_seen(idxs):
    seen = set()
    out = []
    for idx in idxs:
        for k in idx:
            if k not in seen:
                seen.add(k)
                out.append(k)
    return out


def applies(p):
    a_idx = p["a"]["index"]
    o_idxs = [o["index"] for o in p["others"]]
    all_idxs = [a_idx] + o_idxs
    all_unique = all(len(set(idx)) == len(idx) for idx in all_idxs)
    how = p["how"]
    sort = p["sort"]

    if how == "outer" and not sort and all_unique:
        fs = _first_seen(all_idxs)
        return fs != sorted(fs)
    if how == "left" and sort:
        return a_idx != sorted(a_idx)
    if how == "right" and sort and not all_unique:
        cur = list(a_idx)
        for o_idx in o_idxs:
            c = {}
            for k in cur:
                c[k] = c.get(k, 0) + 1
            nxt = []
            for k in o_idx:
                nxt.extend([k] * max(1, c.get(k, 0)))
            cur = nxt
        return cur != sorted(cur)
    if how == "inner" and sort and not all_unique:
        common = set.intersection(*(set(idx) for idx in all_idxs))
        kept = [k for k in a_idx if k in common]
        return kept != sorted(kept)
    return False


def workaround(p):
    import pandas as pd

    frame = pd.DataFrame(1.0, index=p["a"]["index"], columns=p["a"]["cols"])
    if p.get("kind") == "series":
        others = [pd.Series(2.0, index=o["index"], name=o["cols"][0]) for o in p["others"]]
    else:
        others = [pd.DataFrame(2.0, index=o["index"], columns=o["cols"]) for o in p["others"]]
    sort_arg = True if p["how"] == "outer" else p["sort"]
    result = frame.join(others, how=p["how"], sort=sort_arg)
    if p["sort"] or p["how"] == "outer":
        result = result.sort_index()
    return [str(label) for label in result.index]
