import random


def sample(rng: random.Random):
    op = rng.choice(["max", "min"])
    dtype = rng.choice(["float64", "int64", "float32", "Float64"])
    container = rng.choice(["series", "df"])
    min_periods = rng.choice([1, 2, 3])
    n = rng.randint(4, 7)
    if dtype == "int64":
        values = [rng.randint(-20, 20) for _ in range(n)]
    else:
        values = [round(rng.uniform(-25.0, 25.0), 2) for _ in range(n)]
        if rng.random() < 0.35:
            for _ in range(rng.randint(1, 2)):
                values[rng.randrange(n)] = None

    mode = rng.choice(["dec", "ordered", "const"])
    if mode == "const":
        w = rng.randint(1, 3)
        window = [w] * n
    elif mode == "ordered":
        starts = [0]
        for i in range(1, n):
            starts.append(rng.randint(starts[-1], i))
        window = [(i + 1) - starts[i] for i in range(n)]
    else:
        starts = []
        max_s = 0
        for i in range(n - 1):
            s = rng.randint(max_s, i)
            starts.append(s)
            max_s = s
        if max_s == 0:
            starts[n - 2] = n - 2
            max_s = n - 2
        last_s = rng.randint(0, max_s - 1)
        starts.append(last_s)
        window = [(i + 1) - starts[i] for i in range(n)]
        if max_s < n and rng.random() < 0.7:
            if op == "max":
                values[last_s] = 100 if dtype == "int64" else 100.0
            else:
                values[last_s] = -100 if dtype == "int64" else -100.0
    return {
        "values": values,
        "window": window,
        "op": op,
        "container": container,
        "dtype": dtype,
        "min_periods": min_periods,
    }


def applies(p):
    values = p["values"]
    window = p["window"]
    op = p["op"]
    minp = p.get("min_periods", 1)
    max_start = -1
    for i, size in enumerate(window):
        end = i + 1
        start = max(end - size, 0)
        if start < max_start:
            # Re-included slice is [start, max_start)
            full = [v for v in values[start:end] if v is not None]
            recent = [v for v in values[max_start:end] if v is not None]
            if len(full) >= minp:
                if len(recent) < minp:
                    return True
                full_ext = max(full) if op == "max" else min(full)
                rec_ext = max(recent) if op == "max" else min(recent)
                if full_ext != rec_ext:
                    return True
        if start > max_start:
            max_start = start
    return False


def workaround(p):
    values = p["values"]
    minp = p.get("min_periods", 1)
    out = []
    for i, size in enumerate(p["window"]):
        end = i + 1
        start = max(end - size, 0)
        chunk = [v for v in values[start:end] if v is not None]
        if len(chunk) < minp:
            out.append(None)
        else:
            out.append(float(max(chunk) if p["op"] == "max" else min(chunk)))
    return out
