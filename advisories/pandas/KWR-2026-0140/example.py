import pandas as pd

df = pd.DataFrame({"a": [1, 2], "b": [3.0, 4.0], "c": [5, 6]})
print(df.shift(1, axis=1))
