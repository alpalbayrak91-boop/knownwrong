"""numpy: boolean array == True stores 254 instead of 1 in the result bytes for length >= 32."""


def cases():
    return [
        ("32 Trues == True", True, {"values": [True] * 32, "scalar": True}),
        ("40 mixed == True", True, {"values": [True, False] * 20, "scalar": True}),
        ("64 mixed == True", True, {"values": [False, True] * 32, "scalar": True}),
        ("31 Trues == True (below SIMD threshold)", False, {"values": [True] * 31, "scalar": True}),
        ("32 Trues == False", False, {"values": [True] * 32, "scalar": False}),
        ("32 Trues == 1 (int scalar)", False, {"values": [True] * 32, "scalar": 1}),
    ]


def observed(p):
    import numpy as np
    a = np.array(p["values"], dtype=bool)
    # The comparison result is a boolean array; its raw byte representation is what is wrong.
    return (a == p["scalar"]).view("uint8").tolist()


def expected(p):
    # Documented rule: comparing a boolean array with a boolean scalar yields a boolean array
    # whose elements are True/False, i.e. bytes 1/0 when viewed as uint8.
    s = bool(p["scalar"])
    return [1 if (bool(v) == s) else 0 for v in p["values"]]
