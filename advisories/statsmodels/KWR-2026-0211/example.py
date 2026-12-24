from statsmodels.stats.proportion import tost_proportions_2indep
from statsmodels.stats.rates import tost_poisson_2indep

r_pois = tost_poisson_2indep(60, 100.0, 30, 100.0, 1.0, 3.0, method="score")
r_prop = tost_proportions_2indep(20, 50, 10, 50, 0.0, 0.5, method="wald")
print(f"poisson={r_pois.pvalue:.6f} proportions={r_prop.pvalue:.6f}")
