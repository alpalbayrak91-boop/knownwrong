from scipy.stats import fisher_exact

table = [[345, 455], [260, 345]]
oddsratio, pvalue = fisher_exact(table)
print("fisher_exact p-value:", pvalue)
