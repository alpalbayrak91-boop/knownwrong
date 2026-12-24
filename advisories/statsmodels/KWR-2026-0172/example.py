import numpy as np
from statsmodels.tsa.exponential_smoothing.ets import ETSModel

init = np.array([10.0, 0.0, -5.0, 2.0])
endog = np.tile(init + 10.0, 4)
model = ETSModel(endog, seasonal="add", seasonal_periods=4,
                 initialization_method="known", initial_level=10.0, initial_seasonal=init)
res = model.smooth([0.0001, 0.0001])
print("first cycle fitted:", [round(float(v), 2) for v in res.fittedvalues[:4]])
