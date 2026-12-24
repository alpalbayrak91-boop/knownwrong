from statsmodels.stats.proportion import score_test_proportions_2indep

res = score_test_proportions_2indep(7, 34, 1, 34, value=0.2, compare="diff")
print(f"prop2_null={res.prop2_null:.6f} pvalue={res.pvalue:.6f}")
