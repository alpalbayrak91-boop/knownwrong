import pandas as pd

orders = pd.DataFrame({"status": ["open", "closed"]})
orders["region"] = pd.Series(["east", "west"], dtype=object)
_ = orders["status"]
_ = orders[orders["region"] == "east"]
orders.at[0, "status"] = "shipped"
print(orders.to_numpy()[0, 0])
