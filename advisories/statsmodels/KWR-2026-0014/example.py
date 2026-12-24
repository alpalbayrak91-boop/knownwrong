from statsmodels.stats.descriptivestats import describe

weights = [68.2, 71.5, 64.0, 75.3, 69.8, 72.1, 66.4, 70.9]
summary = describe(weights)
print(summary.loc[["mean", "std", "std_err", "lower_ci", "upper_ci"]])
