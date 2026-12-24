import pandas as pd

latency = pd.Timedelta("1us 500ns")
print(latency.total_seconds())
