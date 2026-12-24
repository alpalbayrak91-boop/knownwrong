from statsmodels.stats.proportion import confint_proportions_2indep

low, upp = confint_proportions_2indep(7, 10, 10, 10, compare="ratio", method="score")
print(f"estimate: {(7 / 10) / (10 / 10):.3f}")
print(f"95% score CI: ({low}, {upp})")
