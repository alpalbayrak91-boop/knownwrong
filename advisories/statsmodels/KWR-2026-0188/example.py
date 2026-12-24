import inspect
from statsmodels.tsa.holtwinters import ExponentialSmoothing

y = [4.0, 6.0, 8.0, 10.0, 12.0, 16.0]
if "use_boxcox" in inspect.signature(ExponentialSmoothing).parameters:
    fit = ExponentialSmoothing(y, use_boxcox=0.5).fit(smoothing_level=1.0, optimized=False)
else:
    fit = ExponentialSmoothing(y).fit(smoothing_level=1.0, optimized=False, use_boxcox=0.5)
print("level[-1]:", round(float(list(fit.level)[-1]), 6))
