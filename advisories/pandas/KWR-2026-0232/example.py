import pandas as pd

df = pd.DataFrame({"team": ["A", "A", "B", "B"], "score": [10.0, 20.0, 30.0, 40.0]}, index=[3, 1, 2, 0])
print(df.groupby("team").transform(lambda g: g.sort_index()))
