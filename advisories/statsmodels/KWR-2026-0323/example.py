from statsmodels.stats.rates import (
    power_equivalence_neginb_2indep,
    power_equivalence_poisson_2indep,
)

p_pois = power_equivalence_poisson_2indep(1.0, 1.0, 200, 0.8, 1.25, nobs_ratio=2.0)
p_nb = power_equivalence_neginb_2indep(1.2, 1.0, 200, 0.8, 1.25, nobs_ratio=4.0, dispersion=0.1)
print(f"poisson={p_pois:.4f} neginb={p_nb:.4f}")
