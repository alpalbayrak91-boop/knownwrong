from scipy.special import hyperu

for a in (0.05, 0.1, -0.1):
    print(f"a={a}: hyperu({a}, 1, 0.01) = {hyperu(a, 1.0, 0.01):.6g}")
