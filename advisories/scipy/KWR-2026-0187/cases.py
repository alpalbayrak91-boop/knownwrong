"""scipy.special.hyperu fails for b=1 and very small positive a and x (gh-15650)."""
import math


def cases():
    return [
        ("a=0.1, x=0.01", True, {"a": 0.1, "b": 1.0, "x": 0.01}),
        ("a=0.1, x=0.02", True, {"a": 0.1, "b": 1.0, "x": 0.02}),
        ("a=0.05, x=0.005", True, {"a": 0.05, "b": 1.0, "x": 0.005}),
        ("larger a=0.3, same small x", False, {"a": 0.3, "b": 1.0, "x": 0.01}),
        ("x=2, outside the small-x region", False, {"a": 0.1, "b": 1.0, "x": 2.0}),
        ("a=1.5, outside the small-a region", False, {"a": 1.5, "b": 1.0, "x": 0.01}),
    ]


def expected(p):
    # All cases have b = 1. DLMF 13.3.7 gives
    #   U(a,1,x) = -1/Gamma(a) * sum_{k>=0} (a)_k/(k!)^2 * x^k
    #              * (log(x) + psi(a+k) - 2*psi(1+k)).
    # Also psi(1+k) = -EulerGamma + H_k. For positive x this series
    # converges for every finite x; 80 terms are ample for these inputs.
    a, x = p["a"], p["x"]
    euler_gamma = 0.577215664901532860606512090082402431

    # Compute psi(a) by recurring backward from z = a + 40. The asymptotic
    # expansion through z**-8 makes its truncation error negligible here.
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
    pochhammer = 1.0   # (a)_k
    factorial = 1.0    # k!
    harmonic = 0.0     # H_k
    psi_ak = psi_a     # psi(a+k)
    log_x = math.log(x)
    for k in range(80):
        coefficient = pochhammer / (factorial * factorial) * x ** k
        total += coefficient * (
            log_x + psi_ak - 2.0 * (-euler_gamma + harmonic)
        )
        pochhammer *= a + k
        factorial *= k + 1
        harmonic += 1.0 / (k + 1)
        psi_ak += 1.0 / (a + k)
    return -total / math.gamma(a)


def observed(p):
    from scipy.special import hyperu
    return float(hyperu(p["a"], p["b"], p["x"]))
