import pandas as pd

df = pd.DataFrame({"token": [b"\x01\x02", b"abc"]}).convert_dtypes()
print(df["token"].tolist(), df["token"].dtype)
