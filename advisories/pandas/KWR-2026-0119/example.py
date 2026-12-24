import pandas as pd

df = pd.DataFrame({
    "region": ["east", "east", "west", "west"],
    "priority": pd.Categorical(["high", "low", "high", "low"], categories=["low", "high"], ordered=True),
    "tickets": [12, 4, 9, 7],
})
gb = df.groupby(["region", "priority"], sort=False, observed=False)
print(gb.get_group(("east", "low"))["tickets"].tolist())
