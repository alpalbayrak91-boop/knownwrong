import pandas as pd

df = pd.DataFrame({"A": [0, 0], "B": ["s1", "s2"], "C": [pd.Period("2021", "Y"), pd.Period("2022", "Y")]})
wide = df.set_index(["A", "B"])["C"].unstack("B")
print(wide.reindex(columns=["s2"]))
