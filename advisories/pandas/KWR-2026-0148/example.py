import pandas as pd

vals = ["2023-10-15T10:30:00-12:00", "2023-10-15T14:30:00"]
print([ts.isoformat() for ts in pd.to_datetime(vals, format="ISO8601", utc=True)])
