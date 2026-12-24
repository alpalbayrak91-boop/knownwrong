import pandas as pd

records = [
    {"account": "AC-1", "region": "East", None: "legacy-a"},
    {"account": "AC-2", "region": "West", None: "legacy-b"},
]
df = pd.DataFrame.from_records(records)
print(df)
