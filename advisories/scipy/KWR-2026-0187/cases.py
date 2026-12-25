"""scipy.special.hyperu returns huge negative spikes for b=1, small non-integer a, and small x (gh-15650)."""
import math


def cases():
    return [
        ("a=0.1, b=1, x=0.01", True, {"a": 0.1, "b": 1.0, "x": 0.01}),
        ("a=0.1, b=1, x=0.02", True, {"a": 0.1, "b": 1.0, "x": 0.02}),
        ("a=-0.1, b=1, x=0.01 (negative a)", True, {"a": -0.1, "b": 1.0, "x": 0.01}),
        ("a=0.05, b=1, x=0.005", True, {"a": 0.05, "b": 1.0, "x": 0.005}),
        ("a=0.1, b=1, x=0.001 (below a**2 / 2)", False, {"a": 0.1, "b": 1.0, "x": 0.001}),
        ("a=0.1, b=1, x=0.03 (ratio below 1e9)", False, {"a": 0.1, "b": 1.0, "x": 0.03}),
        ("larger a=0.3, b=1, x=0.01", False, {"a": 0.3, "b": 1.0, "x": 0.01}),
        ("b=0.5 (non-unit b unaffected)", False, {"a": 0.1, "b": 0.5, "x": 0.01}),
        ("x=2, outside small-x region", False, {"a": 0.1, "b": 1.0, "x": 2.0}),
    ]


def _hyp1f1(a, b, x):
    term = 1.0
    total = 1.0
    for k in range(1, 120):
        term *= (a + k - 1.0) * x / ((b + k - 1.0) * k)
        total += term
        if abs(term) <= abs(total) * 1e-16:
            break
    return total


def expected(p):
    a, b, x = p["a"], p["b"], p["x"]
    if b != 1.0:
        t1 = (math.gamma(1.0 - b) / math.gamma(a - b + 1.0)) * _hyp1f1(a, b, x)
        t2 = (math.gamma(b - 1.0) / math.gamma(a)) * (x ** (1.0 - b)) * _hyp1f1(a - b + 1.0, 2.0 - b, x)
        return t1 + t2

    euler_gamma = 0.577215664901532860606512090082402431
    n = 40
    z = a + n
    z2 = z * z
    psi_a = (
        math.log(z)
        - 0.5 / z
        - 1.0 / (12.0 * z2)
        + 1.0 / (120.0 * z2 ** 2)
        - 1.0 / (252.0 * z2 ** 3)
        + 1.0 / (240.0 * z2 ** 4)
    )
    for j in range(n):
        psi_a -= 1.0 / (a + j)

    total = 0.0
    pochhammer = 1.0
    factorial = 1.0
    harmonic = 0.0
    psi_ak = psi_a
    log_x = math.log(x)
    for k in range(90):
        coefficient = pochhammer / (factorial * factorial) * (x ** k)
        total += coefficient * (log_x + psi_ak - 2.0 * (-euler_gamma + harmonic))
        pochhammer *= a + k
        factorial *= k + 1
        harmonic += 1.0 / (k + 1)
        psi_ak += 1.0 / (a + k)
    return -total / math.gamma(a)


def observed(p):
    from scipy.special import hyperu
    return float(hyperu(p["a"], p["b"], p["x"]))
