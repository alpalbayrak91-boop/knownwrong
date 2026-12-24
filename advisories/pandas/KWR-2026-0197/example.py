import pandas as pd

df = pd.DataFrame({"dept": ["eng", "eng", "eng"], "score": pd.array([85.0, pd.NA, 92.0], dtype="Float64")})
print(df.groupby("dept")["score"].rank(na_option="bottom"))
