import datetime
import random


def _index_days(p):
    base = datetime.date.fromisoformat(p["start"])
    n = p["n"]
    order = p["idx_order"]
    if order == "mono_inc_freq":
        return [(base + datetime.timedelta(days=i)).isoformat() for i in range(n)]
    days = [(base + datetime.timedelta(days=i * 2)).isoformat() for i in range(n)]
    if order == "mono_dec_nofreq":
        return list(reversed(days))
    if order == "nonmono":
        return [days[-1], days[0]] + days[1:-1]
    if order == "dup":
        return days[:2] + [days[1]] + days[2:]
    return days


def sample(rng: random.Random):
    idx_order = rng.choice([
        "mono_inc_freq",
        "mono_inc_nofreq",
        "mono_dec_nofreq",
        "nonmono",
        "dup",
    ])
    if idx_order == "dup":
        op = "get_indexer_for"
    else:
        op = rng.choice(["get_indexer", "get_indexer_for", "series_reindex", "df_reindex"])

    start = datetime.date(2019, rng.randint(1, 12), rng.randint(1, 20)).isoformat()
    n = rng.choice([3, 5, 10, 25, 26, 50, 400])
    p_tmp = {"start": start, "n": n, "idx_order": idx_order}
    days = _index_days(p_tmp)
    present_sample = rng.sample(days, min(6, len(days)))
    missing_day = (datetime.date.fromisoformat(start) - datetime.timedelta(days=10)).isoformat()
    pool = present_sample + [missing_day]

    ntargets = rng.randint(2, 4)
    targets = []
    for _ in range(ntargets):
        kind = rng.choice(["ts", "dt", "date", "date", "nat"])
        if kind == "nat":
            targets.append(["nat", None])
        else:
            targets.append([kind, rng.choice(pool)])
    if all(k == "nat" for k, _ in targets):
        targets[0] = [rng.choice(["ts", "dt", "date"]), rng.choice(present_sample)]

    return {
        "op": op,
        "idx_order": idx_order,
        "start": start,
        "n": n,
        "targets": targets,
    }


def applies(p):
    non_nat = [(k, t) for k, t in p["targets"] if k != "nat"]
    if not non_nat:
        return False
    if non_nat[0][0] not in ("ts", "dt"):
        return False
    if not any(k == "date" for k, _ in non_nat):
        return False
    days_set = set(_index_days(p))
    if p["idx_order"] == "dup":
        return any(k == "nat" or t in days_set for k, t in p["targets"])
    return any(k == "date" and t in days_set for k, t in non_nat)


def workaround(p):
    import pandas as pd

    days = _index_days(p)
    if p["idx_order"] == "mono_inc_freq":
        idx = pd.date_range(days[0], periods=len(days), freq="D")
    else:
        idx = pd.DatetimeIndex(days)
    targets = [pd.NaT if k == "nat" else pd.Timestamp(t) for k, t in p["targets"]]
    op = p["op"]
    if op == "get_indexer":
        return [int(v) for v in idx.get_indexer(targets)]
    if op == "get_indexer_for":
        return [int(v) for v in idx.get_indexer_for(targets)]
    if op == "series_reindex":
        s = pd.Series(list(range(len(idx))), index=idx)
        return [None if pd.isna(v) else int(v) for v in s.reindex(targets).tolist()]
    df = pd.DataFrame({"v": list(range(len(idx)))}, index=idx)
    return [None if pd.isna(v) else int(v) for v in df.reindex(targets)["v"].tolist()]
