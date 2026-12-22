"""pandas.DataFrame.from_records loses values stored under a None dictionary key."""


def cases():
    return [
        ("None key with list values", True,
         {"records": [{"fieldA": "X", "fieldB": "Y", None: ["1000"]},
                      {"fieldA": "Z", "fieldB": "", None: ["900"]}]}),
        ("None key with scalar values", True,
         {"records": [{"fieldA": "X", None: "1000"},
                      {"fieldA": "Z", None: "900"}]}),
        ("single record with a numeric value under None", True,
         {"records": [{"a": 1, None: 7}]}),
        ("ordinary string keys only", False,
         {"records": [{"fieldA": "X", "fieldB": "Y"},
                      {"fieldA": "Z", "fieldB": ""}]}),
        ("string None key rather than the None object", False,
         {"records": [{"fieldA": "X", "None": "1000"},
                      {"fieldA": "Z", "None": "900"}]}),
        ("None is a value rather than a key", False,
         {"records": [{"fieldA": "X", "fieldB": None},
                      {"fieldA": "Z", "fieldB": "Y"}]}),
    ]


def observed(p):
    import pandas as pd
    df = pd.DataFrame.from_records(p["records"])
    values = df.iloc[:, -1].tolist()
    # Normalize scalar missing values to None while preserving list-valued cells.
    return [
        value if isinstance(value, list) else (None if pd.isna(value) else value)
        for value in values
    ]


def expected(p):
    # The columns documentation says "any names not found in the data will become
    # all-NA columns". Here the final key, including a None key, is found in the
    # records, so its stored values must be retained. Only a record that genuinely
    # lacks that key receives a missing value.
    keys = []
    for record in p["records"]:
        for key in record:
            if key not in keys:
                keys.append(key)
    target = keys[-1]
    return [record[target] if target in record else None
            for record in p["records"]]
