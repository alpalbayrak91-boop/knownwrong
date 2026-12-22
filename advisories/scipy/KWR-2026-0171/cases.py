"""levene(center='trimmed') must trim only the center, not the observations.

Affected releases trim each sample at both ends and then compute the deviations
and ANOVA on that reduced sample.  The correct test uses every observation;
only the mean used as each sample's center is computed after trimming.
"""
import math


def cases():
    # With 10 values and proportiontocut=0.2, two values are cut from each end
    # when computing the trimmed mean.
    a = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0]
    b = [2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0, 5.5, 6.0, 20.0]
    c = [0.5, 1.5, 2.5, 3.5, 4.5, 5.5, 6.5, 7.5, 8.5, 9.5]
    d = [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 30.0]
    return [
        ("trimmed, two samples", True,
         {"samples": [a, b], "center": "trimmed", "proportiontocut": 0.2}),
        ("trimmed, three samples", True,
         {"samples": [a, b, c], "center": "trimmed", "proportiontocut": 0.2}),
        ("trimmed, outlier sample", True,
         {"samples": [a, d], "center": "trimmed", "proportiontocut": 0.2}),
        ("mean is not trimmed", False,
         {"samples": [a, b], "center": "mean", "proportiontocut": 0.2}),
        ("median is not trimmed", False,
         {"samples": [a, b], "center": "median", "proportiontocut": 0.2}),
        # floor(0.05 * 10) is zero, so no observations are cut and the old and
        # fixed algorithms coincide.
        ("trimmed option but zero values cut", False,
         {"samples": [a, b], "center": "trimmed", "proportiontocut": 0.05}),
    ]


def _trimmed_mean(x, proportiontocut):
    # trim_mean removes floor(proportiontocut * n) values from each end of the
    # sorted sample and averages the remaining values.
    n = len(x)
    k = int(math.floor(proportiontocut * n))
    remaining = sorted(x)[k:n - k]
    return sum(remaining) / len(remaining)


def _levene(samples, center, proportiontocut):
    groups = []
    for x in samples:
        if center == "trimmed":
            c = _trimmed_mean(x, proportiontocut)
        elif center == "median":
            s = sorted(x)
            n = len(s)
            c = s[n // 2] if n % 2 else 0.5 * (s[n // 2 - 1] + s[n // 2])
        else:
            c = sum(x) / len(x)
        # Crucially, this uses the full x, including observations excluded
        # while estimating a trimmed center.
        groups.append([abs(v - c) for v in x])

    k = len(groups)
    n = sum(len(g) for g in groups)
    means = [sum(g) / len(g) for g in groups]
    grand = sum(sum(g) for g in groups) / n
    ssb = sum(len(g) * (m - grand) ** 2 for g, m in zip(groups, means))
    ssw = sum((v - m) ** 2 for g, m in zip(groups, means) for v in g)
    return (ssb / (k - 1)) / (ssw / (n - k))


def observed(p):
    from scipy import stats
    w, _ = stats.levene(*p["samples"], center=p["center"],
                        proportiontocut=p["proportiontocut"])
    return float(w)


def expected(p):
    # The documented Levene statistic is the one-way ANOVA F statistic of
    # "Zij = |Yij - center_i|".  For center='trimmed', center_i is the
    # trim_mean of sample i; trimming does not remove observations from Zij.
    return _levene(p["samples"], p["center"], p["proportiontocut"])
