import pandas as pd

orders = pd.DataFrame(
    {"acct": ["A1", "A1", "A2"], "order": ["O1", "O2", "O3"]},
    dtype=pd.StringDtype(),
).set_index(["acct", "order"])
owners = pd.DataFrame(
    {"acct": ["A1"], "rep": ["Kim"]},
    dtype=pd.StringDtype(),
).set_index(["acct", "rep"])
joined = orders.join(owners, how="inner")
print(len(joined))
