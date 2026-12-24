import pandas as pd

sales = pd.Series(
    [120.0, 95.0, 80.0, 110.0],
    index=pd.MultiIndex.from_arrays(
        [["West", "East", "West", "East"], ["Q2", "Q1", "Q1", "Q2"]]
    ),
)
print(sales.unstack(sort=False))
