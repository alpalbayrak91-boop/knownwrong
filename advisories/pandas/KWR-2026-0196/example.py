import pandas as pd

prices = pd.DataFrame(
    {"ref": ["ref", "ref"], "date": pd.to_datetime(["2019-01-31", "2019-02-01"]), "value": [100.0, 100.0]}
).set_index(["ref", "date"])
weights = pd.DataFrame(
    {"ref": ["ref", "ref"], "date": pd.to_datetime(["2019-02-01", "2019-02-01"]), "code": ["A", "B"], "value": [0.75, 0.25]}
).set_index(["ref", "date", "code"])
out = weights.mul(prices).query("code == 'A'").reset_index("ref", drop=True)["value"].loc[:"2019-01-31"]
print(out)
