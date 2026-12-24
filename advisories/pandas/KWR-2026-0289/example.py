import pandas as pd

ratios = pd.DataFrame({
    "growth": [0.12, float("inf"), 0.05, 0.25],
    "margin": [0.18, 0.22, 0.15, 0.30],
})
print(ratios.rank())
