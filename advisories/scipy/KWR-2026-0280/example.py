import numpy as np
from scipy.signal import resample

days = np.arange("2023-01-01", "2024-01-01", dtype="datetime64[D]").astype("datetime64[ns]")
temps = 10 + 8 * np.sin(np.arange(365) * 2 * np.pi / 365)       # one reading per day
_, new_days = resample(temps, 400, t=days)                      # 400 evenly spaced readings
print(new_days[-3:].astype("datetime64[D]"))
