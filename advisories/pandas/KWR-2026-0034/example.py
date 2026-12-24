import pandas as pd

trades = pd.DataFrame({"sym": pd.Categorical(["AAPL", "MSFT"], ["AAPL", "MSFT"]), "desk": ["EQ", "EQ"], "t": [2, 3]})
quotes = pd.DataFrame({"sym": pd.Categorical(["AAPL", "MSFT"], ["MSFT", "AAPL"]), "desk": ["EQ", "EQ"], "t": [1, 2], "px": [150, 320]})
print(pd.merge_asof(trades, quotes, on="t", by=["sym", "desk"])["px"].tolist())
