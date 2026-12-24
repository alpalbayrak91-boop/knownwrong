import pandas as pd

def scale(values, index):
    return values * 2.0

df = pd.DataFrame({"group": [0, 1, 0, 1], "vals": [10.0, 20.0, 30.0, 40.0]}, index=[3, 2, 1, 0])
print(df.groupby("group")["vals"].transform(scale, engine="numba"))
