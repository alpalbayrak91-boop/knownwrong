import pandas as pd

counts = pd.DataFrame([[1, 2], [3, 4]], index=["a", "b"], columns=["q", "w"], dtype="uint8")
expanded = counts.reindex(index=["a", "b", "c"], columns=["q", "w", "e"], fill_value=0)
print(expanded)
