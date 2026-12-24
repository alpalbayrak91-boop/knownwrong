import pandas as pd

scores = pd.DataFrame({"score": pd.Series([85, 92, 78], dtype="Int64")})
temp_cols = [col.startswith("tmp_") for col in scores.columns]
scores.loc[:, temp_cols] = pd.NA
print(scores)
