"""pandas 1.3.0-1.3.3 convert_dtypes() replaces bytes values with their repr strings."""


def cases():
    # Payloads cannot contain bytes, so bytes values are carried as latin-1 text;
    # latin-1 round-trips every byte value from 0 through 255.
    return [
        ("DataFrame single bytes value", True,
         {"container": "df", "kind": "bytes", "values": ["binary-string"], "convert_string": True, "infer_objects": True}),
        ("DataFrame multiple bytes values with None", True,
         {"container": "df", "kind": "bytes", "values": ["abc", None, "xyz"], "convert_string": True, "infer_objects": True}),
        ("DataFrame bytes with infer_objects=False", True,
         {"container": "df", "kind": "bytes", "values": ["\x00\x01\xff"], "convert_string": True, "infer_objects": False}),
        ("Series single bytes value", True,
         {"container": "series", "kind": "bytes", "values": ["abc"], "convert_string": True, "infer_objects": True}),
        ("DataFrame plain text remains text", False,
         {"container": "df", "kind": "str", "values": ["binary-string"], "convert_string": True, "infer_objects": True}),
        ("DataFrame bytes with convert_string=False", False,
         {"container": "df", "kind": "bytes", "values": ["abc"], "convert_string": False, "infer_objects": True}),
        ("DataFrame mixed bytes and str", False,
         {"container": "df", "kind": "mixed", "values": [["bytes", "abc"], ["str", "xyz"]], "convert_string": True, "infer_objects": True}),
        ("Series text resembling bytes repr", False,
         {"container": "series", "kind": "str", "values": ["b'abc'"], "convert_string": True, "infer_objects": True}),
    ]


def _decode(p):
    if p["kind"] == "bytes":
        return [None if v is None else v.encode("latin-1") for v in p["values"]]
    if p["kind"] == "mixed":
        return [v.encode("latin-1") if t == "bytes" else v for t, v in p["values"]]
    return list(p["values"])


def observed(p):
    import pandas as pd

    values = _decode(p)
    if p["container"] == "df":
        obj = pd.DataFrame({"data": values})
        converted = obj.convert_dtypes(infer_objects=p["infer_objects"], convert_string=p["convert_string"])["data"]
    else:
        obj = pd.Series(values)
        converted = obj.convert_dtypes(infer_objects=p["infer_objects"], convert_string=p["convert_string"])

    output = []
    for value in converted.tolist():
        if pd.isna(value):
            output.append(["na", None])
        elif isinstance(value, bytes):
            output.append(["bytes", value.hex()])
        elif isinstance(value, str):
            output.append(["str", value])
        else:
            output.append(["other", str(value)])
    return output


def expected(p):
    out = []
    for v in _decode(p):
        if v is None:
            out.append(["na", None])
        elif isinstance(v, bytes):
            out.append(["bytes", v.hex()])
        else:
            out.append(["str", v])
    return out
