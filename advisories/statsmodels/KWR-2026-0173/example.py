from statsmodels.distributions.copula.archimedean import FrankCopula

cop = FrankCopula()
for theta in (0.05, 0.01, -0.01, 0.0001):
    print(theta, round(float(cop.tau(theta)), 6))
