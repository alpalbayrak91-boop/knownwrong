import random


def sample(rng: random.Random):
    n = rng.randint(1, 10)
    closed = rng.choice(["right", "left", "both", "neither"])
    mode = rng.choice(["nonempty_first", "empty_first", "no_empty", "real_overlap", "both_empty"])
    left, right = [], []
    cur = rng.randint(-10, 10)
    emp_pos = rng.randrange(n)
    for i in range(n):
        w = rng.randint(1, 5)
        if i == emp_pos and mode == "nonempty_first":
            left.extend([cur, cur])
            right.extend([cur + w, cur])
        elif i == emp_pos and mode == "empty_first":
            left.extend([cur, cur])
            right.extend([cur, cur + w])
        elif i == emp_pos and mode == "both_empty":
            left.extend([cur, cur])
            right.extend([cur, cur])
        elif i == emp_pos and mode == "real_overlap":
            left.extend([cur, cur])
            right.extend([cur + w, cur + w + 1])
        else:
            left.append(cur)
            right.append(cur + w)
        cur += w + rng.randint(0, 2)
    return {"left": left, "right": right, "closed": closed}


def _has_real_overlap(left, right, closed):
    for i in range(len(left)):
        for j in range(i + 1, len(left)):
            lo = max(left[i], left[j])
            hi = min(right[i], right[j])
            if lo < hi or (closed == "both" and lo == hi):
                return True
    return False


def applies(p):
    left, right, closed = p["left"], p["right"], p["closed"]
    if closed == "both" or _has_real_overlap(left, right, closed):
        return False
    # In pandas < 2.0, IntervalTree._left_sorter used unstable np.argsort(self.left)
    # without breaking ties on self.right. For small sorted arrays input order is preserved.
    for i in range(len(left)):
        for j in range(i + 1, len(left)):
            if left[i] == left[j] and right[i] > left[i] and right[j] == left[j]:
                return True
    return False


def workaround(p):
    left, right, closed = p["left"], p["right"], p["closed"]
    for i in range(len(left)):
        for j in range(i + 1, len(left)):
            lo = max(left[i], left[j])
            hi = min(right[i], right[j])
            if lo < hi or (closed == "both" and lo == hi):
                return True
    return False
