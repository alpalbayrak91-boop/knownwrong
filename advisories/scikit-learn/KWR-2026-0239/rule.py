"""Condition, sampler, and workaround for KWR-2026-0239."""


def sample(rng):
    fn = rng.choice(["nmi", "ami"])
    method = rng.choice(["min", "geometric", "arithmetic", "max"])
    swap = rng.choice([False, True])
    mode = rng.randint(0, 9)

    if mode in (0, 1, 2, 3, 4):
        if rng.random() < 0.55:
            n = rng.choice([199, 301, 313, 468, 469, 470, 471, 499, 501, 526])
        else:
            n = rng.randint(4, 250)
        k = rng.randint(1, min(n - 1, rng.choice([1, 2, 5, max(1, n // 2), n - 1])))
        ones_at = sorted(rng.sample(range(n), k))
        if mode == 4:
            x_ones_at = [] if rng.random() < 0.5 else list(range(n))
            return {"fn": fn, "n": n, "ones_at": ones_at, "average_method": method,
                    "x_const": False, "x_ones_at": x_ones_at, "swap": swap}
        return {"fn": fn, "n": n, "ones_at": ones_at, "average_method": method, "x_const": True, "swap": swap}

    if mode == 5:
        n = rng.randint(3, 300)
        ones_at = [] if rng.random() < 0.5 else list(range(n))
        return {"fn": fn, "n": n, "ones_at": ones_at, "average_method": method, "x_const": True, "swap": swap}

    n = rng.randint(6, 110) if fn == "ami" else rng.randint(6, 450)
    k1 = rng.randint(1, n - 1)
    ones_at = sorted(rng.sample(range(n), k1))
    if rng.random() < 0.3:
        return {"fn": fn, "n": n, "ones_at": ones_at, "average_method": method,
                "x_const": False, "x_matches_y": True, "swap": swap}
    k2 = rng.randint(1, n - 1)
    x_ones_at = sorted(rng.sample(range(n), k2))
    return {"fn": fn, "n": n, "ones_at": ones_at, "average_method": method,
            "x_const": False, "x_ones_at": x_ones_at, "swap": swap}


def applies(p):
    y_const = len(p["ones_at"]) == 0 or len(p["ones_at"]) == p["n"]
    if p.get("x_const", True):
        x_const = True
    elif p.get("x_matches_y"):
        x_const = y_const
    else:
        x_ones = p.get("x_ones_at", [])
        x_const = len(x_ones) == 0 or len(x_ones) == p["n"]
    return x_const != y_const


def workaround(p):
    from sklearn.metrics import adjusted_mutual_info_score, normalized_mutual_info_score

    n = p["n"]
    y = [0] * n
    for i in p["ones_at"]:
        y[i] = 1
    if p.get("x_const", True):
        x = [0] * n
    elif p.get("x_matches_y"):
        x = y.copy()
    else:
        x = [0] * n
        for i in p.get("x_ones_at", []):
            x[i] = 1
    if p.get("swap", False):
        x, y = y, x
    if (len(set(x)) == 1) != (len(set(y)) == 1):
        return 0.0
    method = p.get("average_method", "arithmetic")
    if p.get("fn", "nmi") == "ami":
        return float(adjusted_mutual_info_score(x, y, average_method=method))
    return float(normalized_mutual_info_score(x, y, average_method=method))
