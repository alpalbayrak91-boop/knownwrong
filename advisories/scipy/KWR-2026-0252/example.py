from scipy.stats import pearsonr

dose_mg = [10, 20, 30, 40, 50, 60]
symptom_score = [8.2, 6.9, 5.4, 4.1, 3.3, 2.0]

result = pearsonr(dose_mg, symptom_score, alternative="less")
print(f"r={result.statistic:.3f}, one-sided p={result.pvalue:.4g}")
