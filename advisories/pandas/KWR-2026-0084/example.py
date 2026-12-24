import pandas as pd

records = pd.DataFrame([[101, "alpha"], [102, "beta"], ["header", 0]], columns=["id", "label"])
clean = records.loc[[0, 1]].copy().convert_dtypes()
print(clean["label"].tolist())
