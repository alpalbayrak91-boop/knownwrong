import numpy as np
import pandas as pd

sales = pd.DataFrame(
    {"Q1": [120, 85, 90], "Q2": [130, 95, 100]},
    index=pd.Index([np.nan, "North", "South"], name="region"),
)
print(sales.stack(future_stack=True))
