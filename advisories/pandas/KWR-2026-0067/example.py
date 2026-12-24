import pandas as pd

events = pd.DataFrame(
    {"clicks": [42, 57]},
    index=pd.DatetimeIndex(["2024-03-01 09:00:00", "2024-03-02 09:00:00"]).as_unit("s"),
)
print(events.to_json())
