import pandas as pd

orders = pd.DataFrame({
    "order_id": [101, 102],
    "q1": [50, 80],
    "q2": [60, 90],
})
long_orders = orders.melt(id_vars="order_id", var_name="order_id")
print(long_orders)
