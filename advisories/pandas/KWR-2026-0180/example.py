import pandas as pd

status = pd.Series(["open", "open", "open"], dtype="string[pyarrow]")
rows = [0, 0, 1]
status.iloc[rows] = ["closed", "closed", "pending"]
print(status.tolist())
