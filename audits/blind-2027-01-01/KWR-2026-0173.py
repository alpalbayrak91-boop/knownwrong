def applies(p):
    if p['fn'] == 'theta_from_tau':
        return 0 < abs(p['tau']) <= 0.105
    return 0 < abs(p['theta']) <= 0.31


def workaround(p):
    from statsmodels.distributions.copula.archimedean import FrankCopula

    def poly(theta):
        return theta / 9.0 - theta ** 3 / 900.0 + theta ** 5 / 52920.0 - theta ** 7 / 2721600.0

    if p['fn'] == 'theta_from_tau':
        tau = p['tau']
        if -0.11 <= tau <= 0.11:
            from scipy.optimize import brentq
            return float(brentq(lambda t: poly(t) - tau, -1.0, 1.0))
        return float(FrankCopula().theta_from_tau(tau))
    theta = p['theta']
    if -1.0 <= theta <= 1.0:
        return float(poly(theta))
    return float(FrankCopula(theta=theta).tau() if p.get('via') == 'init' else FrankCopula().tau(theta))
