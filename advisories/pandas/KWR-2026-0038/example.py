import pandas as pd

sales = pd.DataFrame({
    "region": ["North", "North", "South"],
    "channel": ["web", "web", "store"],
    "amount": [120, 150, 90],
})
summary = sales.pivot_table(index=None, columns=["region", "channel"], values="amount", margins=True, aggfunc="count")
print(summary)
