import pandas as pd

north = pd.DataFrame(
    {"orders": [12, 7]},
    index=pd.CategoricalIndex(["low", "low"], categories=["low", "high"], ordered=False),
)
south = pd.DataFrame(
    {"orders": [19, 25]},
    index=pd.CategoricalIndex(["high", "high"], categories=["high", "low"], ordered=False),
)
print(pd.concat([north, south]))
