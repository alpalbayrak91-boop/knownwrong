"""pandas.read_json rounds large integer strings through float64 during dtype inference."""


def cases():
    return [
        ("9999999999999999, not float64-representable", True, {"values": ["9999999999999999"]}),
        ("10000000000000001, not float64-representable", True, {"values": ["10000000000000001"]}),
        ("2**53 + 1, 16 digits but not representable", True, {"values": ["9007199254740993"]}),
        ("mixed 16/17-digit strings", True, {"values": ["9999999999999998", "9999999999999999",
                                                         "10000000000000001", "10000000000000002"]}),
        ("10000000000000000, 17 digits but exactly representable", False, {"values": ["10000000000000000"]}),
        ("9999999999999998, 16 digits, exactly representable", False, {"values": ["9999999999999998"]}),
        ("2**53, exactly representable", False, {"values": ["9007199254740992"]}),
        ("small integers", False, {"values": ["1", "42", "1000000"]}),
    ]


def observed(p):
    import io
    import pandas as pd
    # Build a JSON document whose single column holds the given strings.
    body = ", ".join('"%s"' % v for v in p["values"])
    text = '{"tid": [%s]}' % body
    # Wrap in StringIO so the literal is accepted on both old and new pandas.
    df = pd.read_json(io.StringIO(text))
    return [int(v) for v in df["tid"].tolist()]


def expected(p):
    # The JSON document contains decimal integer strings; read_json's documented job is to
    # return the values they denote. int() of the string is the exact value, with no
    # floating point involved.
    return [int(v) for v in p["values"]]
