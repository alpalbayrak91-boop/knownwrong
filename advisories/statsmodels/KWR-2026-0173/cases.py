"""FrankCopula.tau loses accuracy and can change sign for small positive theta."""
import math


def cases():
    return [
        ("theta=0.05", True, {"theta": 0.05}),
        ("theta=0.01", True, {"theta": 0.01}),
        ("theta=0.001", True, {"theta": 0.001}),
        ("theta=0.0001", True, {"theta": 0.0001}),
        ("theta=0.5", False, {"theta": 0.5}),
        ("theta=1.0", False, {"theta": 1.0}),
        ("theta=2.0", False, {"theta": 2.0}),
    ]


def observed(p):
    from statsmodels.distributions.copula.archimedean import FrankCopula
    return float(FrankCopula().tau(p["theta"]))


def same(a, b):
    # At the moderate-theta near misses, the old implementation differs from
    # the correct value only by float32-quadrature rounding (under 2e-6 here).
    # The smallest triggered error is about 1.9e-4, much larger than this
    # tolerance, so ordinary rounding is not mistaken for the small-theta bug.
    return math.isclose(a, b, rel_tol=1e-9, abs_tol=5e-6)


def expected(p):
    # The documented Frank-copula identity (Nelsen, An Introduction to Copulas) is
    #   tau = 1 - 4/theta * (1 - D1(theta)),
    #   D1(theta) = (1/theta) * integral_0^theta t/(exp(t) - 1) dt.
    # Expanding t/(exp(t)-1) = 1 - t/2 + t^2/12 - t^4/720 + ... and
    # integrating term by term gives the rapidly convergent small-theta series
    #   tau = theta/9 - theta^3/900 + theta^5/52920 - theta^7/2721600 + ...
    theta = p["theta"]
    if theta <= 0.5:
        return (theta / 9.0 - theta ** 3 / 900.0
                + theta ** 5 / 52920.0 - theta ** 7 / 2721600.0)

    # For larger theta, evaluate the defining integral directly with Simpson's
    # rule. The removable value of the integrand at zero is one.
    n = 2000
    h = theta / n
    total = 0.0
    for i in range(n + 1):
        t = i * h
        f = 1.0 if t == 0.0 else t / math.expm1(t)
        weight = 1 if i in (0, n) else (4 if i % 2 else 2)
        total += weight * f
    integral = total * h / 3.0
    debye = integral / theta
    return 1.0 - 4.0 / theta * (1.0 - debye)
