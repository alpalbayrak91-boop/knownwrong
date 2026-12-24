import pandas as pd

sales = pd.DataFrame({
    "store": ["north", "north", "south", "south"],
    "amount": [10.0, 30.0, 50.0, 70.0],
    "date": pd.to_datetime(["2020-01-15", "2020-02-15", "2020-01-15", "2020-02-15"]),
})
print(sales.groupby("store").resample("MS", on="date").agg({"amount": "mean"}))
