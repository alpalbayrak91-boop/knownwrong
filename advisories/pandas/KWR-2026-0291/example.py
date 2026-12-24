import numpy as np
import pandas as pd
from pandas.api.indexers import BaseIndexer

class VarWin(BaseIndexer):
    def get_window_bounds(self, num_values, min_periods, center, closed, step=None):
        end = np.arange(1, num_values + 1, dtype="int64")
        start = np.clip(end - np.array([1, 2, 3, 1, 4]), 0, num_values)
        return start, end

s = pd.Series([0.0, 10.0, -10.0, 1.0, 2.0])
print(s.rolling(VarWin(), min_periods=1).max().tolist())
