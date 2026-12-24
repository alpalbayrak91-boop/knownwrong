import pandas as pd

names = pd.Series(["café crème!", "Müller"], dtype="string[pyarrow]")
print(names.str.replace(r"[^\w\s]", "", regex=True).tolist())
