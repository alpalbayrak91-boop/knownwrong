import pandas as pd

df = pd.DataFrame({"v": [10, 20, 30]}, index=pd.Index([2, 1, 3], name="id"))
print(df.sort_index(level="id", ascending=[False]))
