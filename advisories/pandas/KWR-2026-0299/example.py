import pandas as pd

genes = pd.DataFrame({"gene": ["BRCA2", "TP53", "MYC", "KRAS", "EGFR"], "p": [3e-20, 0.04, None, 7e-16, 0.5]}).convert_dtypes()
genes["rank"] = genes["p"].rank()
print(genes)
