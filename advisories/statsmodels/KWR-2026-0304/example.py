from statsmodels.tsa.holtwinters import Holt

endog = [10, 20, 30, 40, 50]
fit = Holt(endog, initialization_method="estimated").fit()
print("predict():", round(float(fit.predict()[0]), 2), "start=len:", round(float(fit.predict(start=len(endog))[0]), 2))
