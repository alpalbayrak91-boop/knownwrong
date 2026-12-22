"""Predictive std must increase with distance from the training feature mean.

With an intercept, fitting centers X by its training mean. The predictive
variance is 1/alpha + (x - mean)^T Sigma (x - mean). In one dimension this
means std(test) > std(reference) exactly when test is farther from the mean.
Affected releases instead use raw x, reversing these trigger comparisons.
"""


def cases():
    x_train = [98.0, 99.0, 100.0, 101.0, 102.0]  # mean 100
    y_train = [197.0, 198.5, 202.0, 202.5, 205.0]
    centered_x = [-2.0, -1.0, 0.0, 1.0, 2.0]     # mean 0
    centered_y = [-3.0, -1.5, 1.0, 3.5, 5.0]
    return [
        ("BayesianRidge, origin versus training mean", True,
         {"model": "bayes", "x_train": x_train, "y_train": y_train,
          "fit_intercept": True, "x_test": 0.0, "x_reference": 100.0}),
        ("BayesianRidge, negative test point versus training mean", True,
         {"model": "bayes", "x_train": x_train, "y_train": y_train,
          "fit_intercept": True, "x_test": -50.0, "x_reference": 100.0}),
        ("ARDRegression, origin versus training mean", True,
         {"model": "ard", "x_train": x_train, "y_train": y_train,
          "fit_intercept": True, "x_test": 0.0, "x_reference": 100.0}),

        # No centering error when the training feature mean is already zero.
        ("BayesianRidge, centered training features", False,
         {"model": "bayes", "x_train": centered_x, "y_train": centered_y,
          "fit_intercept": True, "x_test": 2.0, "x_reference": 0.0}),
        ("ARDRegression, centered training features", False,
         {"model": "ard", "x_train": centered_x, "y_train": centered_y,
          "fit_intercept": True, "x_test": -2.0, "x_reference": 0.0}),

        # Without an intercept the correct variance uses distances from zero.
        ("BayesianRidge, no intercept", False,
         {"model": "bayes", "x_train": x_train, "y_train": y_train,
          "fit_intercept": False, "x_test": 0.0, "x_reference": 100.0}),
    ]


def observed(p):
    import numpy as np
    from sklearn.linear_model import ARDRegression, BayesianRidge

    cls = BayesianRidge if p["model"] == "bayes" else ARDRegression
    model = cls(fit_intercept=p["fit_intercept"])
    x_train = np.asarray(p["x_train"], dtype=float).reshape(-1, 1)
    y_train = np.asarray(p["y_train"], dtype=float)
    model.fit(x_train, y_train)
    x_test = np.asarray(
        [[p["x_test"]], [p["x_reference"]]], dtype=float
    )
    _, std = model.predict(x_test, return_std=True)
    return bool(std[0] > std[1])


def expected(p):
    # The predictive variance rule is
    # "1 / alpha + (x - center)^T Sigma (x - center)". Here Sigma is a
    # positive 1-by-1 posterior covariance for the retained coefficient, and
    # the noise term is identical at both points. Thus comparing squared
    # distances gives the exact std ordering without fitting the model.
    if p["fit_intercept"]:
        center = sum(p["x_train"]) / len(p["x_train"])
    else:
        center = 0.0
    test_distance = (p["x_test"] - center) ** 2
    reference_distance = (p["x_reference"] - center) ** 2
    return test_distance > reference_distance
