import random


def sample(rng: random.Random):
    closed = rng.choice(["right", "left", "both", "neither"])
    mode = rng.choice([
        "nonempty_first",
        "empty_first",
        "no_empty",
        "real_overlap",
        "both_empty",
        "empty_inside",
        "large_shuffled",
        "floats_neg",
    ])
    if mode == "empty_inside":
        a = rng.randint(-10, 10)
        b = a + rng.randint(2, 8)
        c = rng.randint(a + 1, b - 1)
        pairs = [(a, b), (c, c)]
        if rng.random() < 0.5:
            pairs.reverse()
    elif mode == "large_shuffled":
        n = rng.randint(14, 24)
        pairs = []
        cur = rng.randint(-20, 0)
        emp_pos = rng.randrange(n)
        for i in range(n):
            w = rng.randint(1, 4)
            if i == emp_pos:
                if rng.random() < 0.5:
                    pairs.extend([(cur, cur + w), (cur, cur)])
                else:
                    pairs.extend([(cur, cur), (cur, cur + w)])
            else:
                pairs.append((cur, cur + w))
            cur += w + rng.randint(0, 2)
        rng.shuffle(pairs)
    elif mode == "floats_neg":
        n = rng.randint(1, 5)
        pairs = []
        cur = round(rng.uniform(-10.0, 5.0), 1)
        emp_pos = rng.randrange(n)
        for i in range(n):
            w = round(rng.uniform(0.5, 3.0), 1)
            if i == emp_pos:
                pairs.extend([(cur, round(cur + w, 1)), (cur, cur)])
            else:
                pairs.append((cur, round(cur + w, 1)))
            cur = round(cur + w + rng.uniform(0.1, 1.5), 1)
    else:
        n = rng.randint(0, 8)
        pairs = []
        cur = rng.randint(-10, 10)
        emp_pos = rng.randrange(n) if n > 0 else -1
        for i in range(n):
            w = rng.randint(1, 5)
            if i == emp_pos and mode == "nonempty_first":
                pairs.extend([(cur, cur + w), (cur, cur)])
            elif i == emp_pos and mode == "empty_first":
                pairs.extend([(cur, cur), (cur, cur + w)])
            elif i == emp_pos and mode == "both_empty":
                pairs.extend([(cur, cur), (cur, cur)])
            elif i == emp_pos and mode == "real_overlap":
                pairs.extend([(cur, cur + w), (cur, cur + w + 1)])
            else:
                pairs.append((cur, cur + w))
            cur += w + rng.randint(0, 2)
    return {"left": [x[0] for x in pairs], "right": [x[1] for x in pairs], "closed": closed}


def _has_real_overlap(left, right, closed):
    pairs = sorted(zip(left, right))
    for i in range(len(pairs) - 1):
        if pairs[i + 1][0] < pairs[i][1]:
            return True
        if closed == "both" and pairs[i + 1][0] == pairs[i][1]:
            return True
    return False


def applies(p):
    left, right, closed = p["left"], p["right"], p["closed"]
    if closed == "both" or _has_real_overlap(left, right, closed):
        return False
    empties = {l for l, r in zip(left, right) if l == r}
    return any(l in empties and r > l for l, r in zip(left, right))


def workaround(p):
    pairs = sorted(zip(p["left"], p["right"]))
    closed = p["closed"]
    if closed == "both":
        return any(r1 >= l2 for (_, r1), (l2, _) in zip(pairs, pairs[1:]))
    return any(r1 > l2 for (_, r1), (l2, _) in zip(pairs, pairs[1:]))
