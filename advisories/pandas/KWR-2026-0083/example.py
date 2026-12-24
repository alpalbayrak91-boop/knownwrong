import pandas as pd

regions = ["east", "west"]
sales = pd.DataFrame({"revenue": [100, 200]}, index=pd.CategoricalIndex(regions, categories=regions))
targets = pd.DataFrame(
    {"goal": [220, 90]},
    index=pd.CategoricalIndex(list(reversed(regions)), categories=list(reversed(regions))),
)
print(sales.join(targets))
