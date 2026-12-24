"""FrankCopula.tau and theta_from_tau lose accuracy and can change sign for small |theta| or |tau|."""
import math


def cases():
    return [
        ("tau(0.05)", True, {"fn": "tau", "via": "arg", "theta": 0.05}),
        ("tau(0.01)", True, {"fn": "tau", "via": "arg", "theta": 0.01}),
        ("tau(0.0001)", True, {"fn": "tau", "via": "arg", "theta": 0.0001}),
        ("tau(-0.01) negative", True, {"fn": "tau", "via": "arg", "theta": -0.01}),
        ("tau(-0.0001) negative", True, {"fn": "tau", "via": "arg", "theta": -0.0001}),
        ("FrankCopula(theta=0.01).tau()", True, {"fn": "tau", "via": "init", "theta": 0.01}),
        ("theta_from_tau(0.0001)", True, {"fn": "theta_from_tau", "tau": 0.0001}),
        ("theta_from_tau(-0.01)", True, {"fn": "theta_from_tau", "tau": -0.01}),
        ("tau(0.5)", False, {"fn": "tau", "via": "arg", "theta": 0.5}),
        ("tau(1.0)", False, {"fn": "tau", "via": "arg", "theta": 1.0}),
        ("tau(2.0)", False, {"fn": "tau", "via": "arg", "theta": 2.0}),
        ("tau(-0.5)", False, {"fn": "tau", "via": "arg", "theta": -0.5}),
        ("FrankCopula(theta=1.0).tau()", False, {"fn": "tau", "via": "init", "theta": 1.0}),
        ("theta_from_tau(0.2)", False, {"fn": "theta_from_tau", "tau": 0.2}),
    ]


def observed(p):
    from statsmodels.distributions.copula.archimedean import FrankCopula
    if p["fn"] == "theta_from_tau":
        return float(FrankCopula().theta_from_tau(p["tau"]))
    if p.get("via") == "init":
        return float(FrankCopula(theta=p["theta"]).tau())
    return float(FrankCopula().tau(p["theta"]))


def same(a, b):
    # At moderate parameters (|theta| >= 0.4, |tau| >= 0.15), the old float32
    # Debye cutoff shifts tau by less than 3e-6. Inside the condition the error
    # exceeds 7.6e-6 for tau and 8e-5 for theta_from_tau.
    return math.isclose(a, b, rel_tol=1e-6, abs_tol=5e-6)


def _tau_exact(theta):
    if abs(theta) <= 0.8:
        return (
            theta / 9.0
            - theta ** 3 / 900.0
            + theta ** 5 / 52920.0
            - theta ** 7 / 2721600.0
            + theta ** 9 / 131725440.0
        )
    # Defining integral: tau = 1 - 4/theta * (1 - D1(theta)), even/odd symmetry tau(-theta) = -tau(theta)
    sign = -1.0 if theta < 0 else 1.0
    th = abs(theta)
    n = 2000
    h = th / n
    total = 0.0
    for i in range(n + 1):
        t = i * h
        f = 1.0 if t == 0.0 else t / math.expm1(t)
        weight = 1 if i in (0, n) else (4 if i % 2 else 2)
        total += weight * f
    debye = (total * h / 3.0) / th
    return sign * (1.0 - 4.0 / th * (1.0 - debye))


def expected(p):
    if p["fn"] == "theta_from_tau":
        target = p["tau"]
        lo, hi = -20.0, 20.0
        for _ in range(80):
            mid = 0.5 * (lo + hi)
            if _tau_exact(mid) < target:
                lo = mid
            else:
                hi = mid
        return 0.5 * (lo + hi)
    return _tau_exact(p["theta"])
