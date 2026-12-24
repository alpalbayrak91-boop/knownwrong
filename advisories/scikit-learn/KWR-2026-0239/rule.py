"""Condition, sampler, and workaround for KWR-2026-0239."""


def sample(rng):
    method = rng.choice(["min", "geometric", "arithmetic", "max"])
    swap = rng.random() < 0.5
    if rng.random() < 0.5:
        # Exactly one constant labelling; vary n across sizes where roundoff occurs or cancels
        n = rng.choice([469, 500, 468, 470, 471, 499, 501, 300, 301, 400])
        k_ones = rng.choice([1, 2, 3])
        ones_at = sorted(rng.sample(range(n), k_ones))
        return {
            "n": n,
            "ones_at": ones_at,
            "average_method": method,
            "x_const": True,
            "swap": swap,
        }
    else:
        # Either both constant or both nonconstant
        if rng.random() < 0.35:
            n = rng.choice([10, 50, 469, 500])
            return {
                "n": n,
                "ones_at": [],
                "average_method": method,
                "x_const": True,
                "swap": swap,
            }
        n = rng.randint(10, 40)
        k_y = rng.randint(1, n - 1)
        ones_at = sorted(rng.sample(range(n), k_y))
        if rng.random() < 0.4:
            return {
                "n": n,
                "ones_at": ones_at,
                "average_method": method,
                "x_const": False,
                "x_matches_y": True,
                "swap": swap,
            }
        k_x = rng.randint(1, n - 1)
        x_ones_at = sorted(rng.sample(range(n), k_x))
        return {
            "n": n,
            "ones_at": ones_at,
            "average_method": method,
            "x_const": False,
            "x_ones_at": x_ones_at,
            "swap": swap,
        }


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
    from sklearn.metrics import normalized_mutual_info_score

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
    ux = len(set(x))
    uy = len(set(y))
    if (ux == 1) != (uy == 1):
        return 0.0
    return float(normalized_mutual_info_score(x, y, average_method=p.get("average_method", "arithmetic")))
