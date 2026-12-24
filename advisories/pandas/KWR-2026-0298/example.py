import pandas as pd

df = pd.DataFrame({
    "group": ["g1", "g2", "g1", "g2", "g1", "g2"],
    "x": [1.0, 10.0, 2.0, 20.0, 3.0, 30.0],
    "y": [2.0, 5.0, 4.0, 6.0, 6.0, 7.0],
})
print(df.groupby("group")[["x", "y"]].rolling(2, min_periods=2).corr())
