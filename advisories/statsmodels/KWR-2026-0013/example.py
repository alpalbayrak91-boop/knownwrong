from statsmodels.stats.proportion import (
    power_proportions_2indep,
    samplesize_proportions_2indep_onetail,
)

n1 = samplesize_proportions_2indep_onetail(0.1, 0.1, power=0.8, ratio=2.0, alpha=0.05)
pwr = power_proportions_2indep(0.1, 0.1, nobs1=150, ratio=2.0, alpha=0.05).power
print(f"nobs1={n1:.2f} power={pwr:.4f}")
