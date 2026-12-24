from io import StringIO
import pandas as pd

df = pd.read_json(StringIO('{"id": ["9999999999999999", "-9007199254740993"]}'))
print(df["id"].tolist())
