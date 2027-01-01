"""scipy.stats.pearson3: negative skew swaps the tails, and points outside the support give NaN or a bogus density.

Reference values use only the standard library. A Pearson type III variable with zero mean and unit variance and skew g
is X = sign(g) * (G - a) / sqrt(a), with G ~ Gamma(a) and a = 4 / g**2. For |g| >= 0.02 (a <= 10000) the incomplete
gamma function is summed in 50-digit Decimal arithmetic; for smaller nonzero |g| down to 0.000016 Temme's uniform
asymptotic expansion gives >13 digits in O(1) operations.
"""
import math
from decimal import Decimal, getcontext

getcontext().prec = 50
D = Decimal


def _lgamma(a):
    shift = D(0)
    while a < 40:
        shift += a.ln()
        a += 1
    inv = 1 / a
    series = inv / 12 - inv ** 3 / 360 + inv ** 5 / 1260 - inv ** 7 / 1680 + inv ** 9 / 1188
    return (a - D("0.5")) * a.ln() - a + (2 * D(math.pi)).ln() / 2 + series - shift


def _digamma(a):
    shift = D(0)
    while a < 40:
        shift += 1 / a
        a += 1
    inv2 = 1 / (a * a)
    return a.ln() - 1 / (2 * a) - inv2 * (D(1) / 12 - inv2 * (D(1) / 120 - inv2 * (D(1) / 252 - inv2 * D(1) / 240))) - shift


def _lower(a, x):
    """Regularized lower incomplete gamma P(a, x) for Decimal a > 0 and x > 0."""
    term = total = 1 / a
    n = 0
    while True:
        n += 1
        term = term * x / (a + n)
        total += term
        if term < total * D("1e-35") and a + n > x:
            break
    return (a * x.ln() - x - _lgamma(a)).exp() * total


def _temme_gamma(a_flt, z_gamma):
    """Temme (1979) uniform asymptotic expansion for P(a, x), Q(a, x) at large a >= 10000 (x = a + z_gamma * sqrt(a))."""
    u = z_gamma / math.sqrt(a_flt)
    if u <= -1.0:
        return D(0), D(1)
    if abs(u) < 1e-3:
        half_eta2 = u * u * (0.5 - u * (1.0 / 3.0 - u * (0.25 - u * (0.2 - u / 6.0))))
        eta = math.copysign(math.sqrt(2.0 * half_eta2), u)
        c0 = -1.0 / 3.0 + u / 12.0 - 2.0 * u * u / 45.0 + 7.0 * (u ** 3) / 540.0
    else:
        half_eta2 = u - math.log1p(u)
        eta = math.copysign(math.sqrt(2.0 * half_eta2), u)
        c0 = 1.0 / u - 1.0 / eta
    c1 = -1.0 / 540.0 - u / 288.0
    w = eta * math.sqrt(a_flt / 2.0)
    rem = math.exp(-a_flt * half_eta2) / math.sqrt(2.0 * math.pi * a_flt) * (c0 + c1 / a_flt)
    p = max(0.0, min(1.0, 0.5 * math.erfc(-w) - rem))
    q = max(0.0, min(1.0, 0.5 * math.erfc(w) + rem))
    return D(p), D(q)


def _std(skew, z):
    """(lower tail, upper tail) of the standardized Pearson III variable at z, as Decimals."""
    if abs(skew) < 0.000016:
        zf = float(z)
        return D(0.5 * math.erfc(-zf / math.sqrt(2))), D(0.5 * math.erfc(zf / math.sqrt(2)))
    if abs(skew) < 0.02:
        a_flt = 4.0 / (skew * skew)
        zg = float(z) if skew > 0 else -float(z)
        arg_tail = _temme_gamma(a_flt, zg)
        return arg_tail if skew > 0 else (arg_tail[1], arg_tail[0])
    a = D(4) / D(skew) ** 2
    root = a.sqrt()
    arg = a + root * z if skew > 0 else a - root * z
    if arg <= 0:
        arg_tail = (D(0), D(1))
    else:
        p = _lower(a, arg)
        arg_tail = (p, 1 - p)
    return arg_tail if skew > 0 else (arg_tail[1], arg_tail[0])


def _logpdf_std(skew, z):
    if abs(skew) < 0.000016:
        return -0.5 * z * z - 0.5 * math.log(2 * math.pi)
    a = D(4) / D(skew) ** 2
    root = a.sqrt()
    arg = a + D(z) * root if skew > 0 else a - D(z) * root
    if arg < 0:
        return -math.inf
    if arg == 0:
        if a == 1:
            return float(root.ln())
        return math.inf if a < 1 else -math.inf
    return float(root.ln() + (a - 1) * arg.ln() - arg - _lgamma(a))


def _logpdf_float(skew, z):
    a = 4.0 / (skew * skew)
    root = math.sqrt(a)
    arg = a + z * root if skew > 0 else a - z * root
    if arg <= 0:
        return -math.inf
    return math.log(root) + (a - 1) * math.log(arg) - arg - math.lgamma(a)


def _entropy_std(skew):
    if abs(skew) < 0.000016:
        return 0.5 * math.log(2 * math.pi * math.e)
    a = D(4) / D(skew) ** 2
    return float(a + _lgamma(a) + (1 - a) * _digamma(a) - a.ln() / 2)


def _density_integral(skew, lo, hi, weight, steps=2000):
    if skew > 0:
        lo = max(lo, -2.0 / skew + 1e-12)
    elif skew < 0:
        hi = min(hi, -2.0 / skew - 1e-12)
    if lo >= hi:
        return weight(0.5 * (lo + hi))
    h = (hi - lo) / steps
    zs = [lo + i * h for i in range(steps + 1)]
    lps = [_logpdf_float(skew, z) for z in zs]
    finite = [lp for lp in lps if math.isfinite(lp)]
    if not finite:
        return weight(0.5 * (lo + hi))
    peak = max(finite)
    num = den = 0.0
    for i, (z, lp) in enumerate(zip(zs, lps)):
        w = 1 if i in (0, steps) else (4 if i % 2 else 2)
        f = math.exp(lp - peak) if math.isfinite(lp) else 0.0
        num += w * f * weight(z)
        den += w * f
    return weight(0.5 * (lo + hi)) if den == 0.0 else num / den


def cases():
    return [
        ("cdf, skew -2", True, {"func": "cdf", "x": 0.0, "skew": -2.0}),
        ("sf, skew -2", True, {"func": "sf", "x": 0.0, "skew": -2.0}),
        ("cdf, skew -1.7e-5 (just below -0.000016 transition)", True, {"func": "cdf", "x": 0.5, "skew": -0.000017}),
        ("cdf, skew -1", True, {"func": "cdf", "x": -0.5, "skew": -1.0}),
        ("sf, skew -0.5", True, {"func": "sf", "x": 0.5, "skew": -0.5}),
        ("logcdf, skew -1", True, {"func": "logcdf", "x": 0.5, "skew": -1.0}),
        ("cdf, positive skew, left of the support", True, {"func": "cdf", "x": -4.5, "skew": 0.5}),
        ("logpdf, positive skew, left of the support", True, {"func": "logpdf", "x": -5.0, "skew": 1.0}),
        ("pdf, skew 2, left of the support", True, {"func": "pdf", "x": -4.5, "skew": 2.0}),
        ("entropy, skew 2", True, {"func": "entropy", "skew": 2.0}),
        ("conditional expectation in a window, skew -1", True,
         {"func": "expect_window", "skew": -1.0, "lo": -0.5, "hi": 0.5}),
        ("conditional expectation straddling lower support end, skew +1", True,
         {"func": "expect_window", "skew": 1.0, "lo": -3.0, "hi": 1.0}),
        ("cdf, skew +2", False, {"func": "cdf", "x": 0.0, "skew": 2.0}),
        ("cdf, positive skew, exact support boundary", False, {"func": "cdf", "x": -2.0, "skew": 1.0}),
        ("sf, skew +1", False, {"func": "sf", "x": 0.5, "skew": 1.0}),
        ("cdf, zero skew is the normal distribution", False, {"func": "cdf", "x": 0.3, "skew": 0.0}),
        ("pdf, negative skew, inside the support", False, {"func": "pdf", "x": 0.2, "skew": -1.0}),
        ("cdf, positive skew, inside the support", False, {"func": "cdf", "x": 1.5, "skew": 0.5}),
        ("entropy, skew -1", False, {"func": "entropy", "skew": -1.0}),
    ]


def observed(p):
    from scipy.stats import pearson3

    f, k = p["func"], p["skew"]
    loc, scale = p.get("loc", 0.0), p.get("scale", 1.0)
    if f in ("cdf", "sf", "logcdf", "logsf", "pdf", "logpdf"):
        return float(getattr(pearson3, f)(p["x"], k, loc=loc, scale=scale))
    if f == "entropy":
        return [float(pearson3.entropy(k, loc=loc, scale=scale)), 1e-4]
    if f == "expect":
        return [float(pearson3.expect(lambda x: x * x, args=(k,), loc=loc, scale=scale)), 1e-4]
    if f == "expect_window":
        return [float(pearson3.expect(lambda x: x, args=(k,), loc=loc, scale=scale, lb=loc + scale * p["lo"],
                                      ub=loc + scale * p["hi"], conditional=True)), 1e-4]
    raise ValueError(f)


def expected(p):
    f, k = p["func"], p["skew"]
    loc, scale = p.get("loc", 0.0), p.get("scale", 1.0)
    if f in ("cdf", "sf", "logcdf", "logsf"):
        lower, upper = _std(k, D((p["x"] - loc) / scale))
        v = {"cdf": lower, "sf": upper, "logcdf": lower, "logsf": upper}[f]
        if f in ("logcdf", "logsf"):
            return float(v.ln()) if v > 0 else -math.inf
        return float(v)
    if f in ("pdf", "logpdf"):
        lp = _logpdf_std(k, (p["x"] - loc) / scale) - math.log(scale)
        return math.exp(lp) if f == "pdf" else lp
    if f == "entropy":
        return [_entropy_std(k) + math.log(scale), 1e-4]
    if f == "expect":
        return [scale * scale + loc * loc, 1e-4]
    if f == "expect_window":
        return [loc + scale * _density_integral(k, p["lo"], p["hi"], lambda z: z), 1e-4]
    raise ValueError(f)


def same(a, b):
    tol = 1e-7
    if isinstance(b, list):
        (a, _), (b, tol) = a, b
    if math.isnan(a) or math.isnan(b):
        return False
    if math.isinf(a) or math.isinf(b):
        return a == b
    return math.isclose(a, b, rel_tol=tol, abs_tol=1e-12)
