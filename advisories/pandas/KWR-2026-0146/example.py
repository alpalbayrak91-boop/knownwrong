import numpy as np
import pandas as pd

ids = pd.Series([635554097106142143, 635554097106142999], dtype="int64")
targets = np.array([635554097106142079], dtype="uint64")
print(ids.isin(targets).tolist())
