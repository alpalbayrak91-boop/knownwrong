import pandas as pd

events = pd.Series(
    pd.to_datetime(["2026-01-01", "2026-02-01", "2026-03-01"]),
    index=[10, 11, 12],
    name="event_date",
)
py_dates = events.dt.to_pydatetime()
print(py_dates.index.tolist(), py_dates.name)
