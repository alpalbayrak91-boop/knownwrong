import pandas as pd

sales = pd.DataFrame({
    "region": ["North", "South", "South"],
    "channel": ["Web", None, None],
    "amount": [120, 80, 50],
})
print(pd.pivot_table(sales, index="region", columns="channel", values="amount",
                     aggfunc="sum", margins=True, dropna=False))
