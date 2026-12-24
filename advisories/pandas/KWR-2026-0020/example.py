import numpy as np
import pandas as pd

codes = pd.DataFrame({"a": [0, 1, 2], "b": [1, 0, 2]})
print(codes.replace({0: 1, 1: np.nan}))
