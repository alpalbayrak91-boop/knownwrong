from io import StringIO
import pandas as pd

raw = 'order_id,amount\n101,"12.5\x00corrupt"\n102,25.0\n'
df = pd.read_csv(StringIO(raw))
print(df["amount"].tolist())
