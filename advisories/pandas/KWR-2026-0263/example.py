from io import StringIO
import pandas as pd

csv = "deal_id,ticker\n2023552585717263361,AAPL\n,NVDA\n2023552585717263363,MSFT\n"
deals = pd.read_csv(StringIO(csv), engine="pyarrow", dtype={"deal_id": "Int64"})
print(deals["deal_id"].tolist())
