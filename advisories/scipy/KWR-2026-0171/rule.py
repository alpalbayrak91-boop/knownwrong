import random


def _draw(rng, n, kind):
    # Full-precision values: on a coarse grid, observations of different samples can be exactly the same distance from
    # their centers, and whether such a tie is seen depends on the last bit of the centers (Fligner-Killeen ranks them).
    if kind == "normal":
        return [rng.gauss(0, 1) * rng.choice([1, 1, 3]) + rng.choice([0, 0, 2]) for _ in range(n)]
    if kind == "skewed":
        return [rng.expovariate(1.0) * rng.choice([1, 4]) for _ in range(n)]
    if kind == "outlier":
        x = [rng.gauss(0, 1) for _ in range(n)]
        x[rng.randrange(n)] = rng.choice([25.0, -40.0, 100.0])
        return x
    return [float(rng.randint(-8, 30)) for _ in range(n)]       # integers, with ties; levene only


def _spread(groups):
    # the test is undefined when every observation in a group is the same after centering
    return all(len(set(g)) > 3 for g in groups)


def sample(rng: random.Random):
    func = rng.choice(["levene", "fligner"])
    center = rng.choice(["trimmed", "trimmed", "trimmed", "median", "mean"])
    while True:
        k = rng.choice([2, 2, 3, 3, 4, 5])
        form = rng.choice(["lists", "lists", "arrays", "columns", "nan"])
        equal = form == "columns" or rng.random() < 0.4
        size = rng.choice([6, 8, 10, 12, 19, 20, 21, 25, 40, 60])
        sizes = [size] * k if equal else [rng.choice([5, 6, 8, 10, 14, 19, 20, 27, 40]) for _ in range(k)]
        kind = rng.choice(["normal", "normal", "skewed", "outlier", "ints" if func == "levene" else "normal"])
        samples = [_draw(rng, n, kind) for n in sizes]
        if center == "trimmed":
            cut = rng.choice([None, None, 0.0, 0.05, 0.1, 0.1, 0.2, 0.25, 0.3, 0.4])
        else:
            cut = rng.choice([None, 0.2, 0.3])
        if form == "nan":
            samples = [s[:-1] + [None] if rng.random() < 0.7 else s for s in samples]
        used = [[v for v in s if v is not None] for s in samples]
        shown = 0.05 if cut is None else cut
        # an affected release trims the samples before testing: keep at least 4 observations in each, as with fewer it
        # warns (division by zero) and the value is plainly broken
        if center == "trimmed" and any(len(u) - 2 * int(shown * len(u)) < 4 for u in used):
            continue
        if not _spread(used):
            continue
        return {"func": func, "samples": samples, "center": center, "proportiontocut": cut, "form": form}


def applies(p):
    # centre is 'trimmed' and the cut removes at least one observation from at least one sample
    if p["center"] != "trimmed":
        return False
    cut = 0.05 if p["proportiontocut"] is None else p["proportiontocut"]
    return any(int(cut * len([v for v in s if v is not None])) >= 1 for s in p["samples"])


def workaround(p):
    import numpy as np
    from scipy import stats

    # deviations from each full sample's trimmed mean, then the usual tests on the deviations
    cut = 0.05 if p["proportiontocut"] is None else p["proportiontocut"]
    groups = []
    for s in p["samples"]:
        x = np.array([v for v in s if v is not None], dtype=float)
        groups.append(np.abs(x - stats.trim_mean(x, cut)))
    if p["func"] == "levene":
        r = stats.f_oneway(*groups)
        return [float(r[0]), float(r[1])]
    # Fligner-Killeen: rank all deviations together, turn the ranks into normal scores, compare the groups' mean scores
    sizes = [len(g) for g in groups]
    total = sum(sizes)
    ranks = stats.rankdata(np.concatenate(groups))
    score = stats.norm.ppf(ranks / (2.0 * (total + 1.0)) + 0.5)
    parts = np.split(score, np.cumsum(sizes)[:-1])
    stat = sum(n * (part.mean() - score.mean()) ** 2 for n, part in zip(sizes, parts)) / score.var(ddof=1)
    return [float(stat), float(stats.chi2.sf(stat, len(groups) - 1))]
