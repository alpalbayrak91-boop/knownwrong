from io import StringIO
import pandas as pd

raw = "item,qty\nbolt,-1\nnut,260\n"
df = pd.read_csv(StringIO(raw), dtype={"qty": "UInt8"})
print(df["qty"].tolist())
