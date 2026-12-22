"""pandas 1.3.x convert_dtypes() replaces bytes values with their repr strings."""


def cases():
    # Payloads cannot contain bytes, so bytes values are carried as latin-1 text;
    # latin-1 round-trips every byte value from 0 through 255.
    return [
        ("single bytes value", True,
         {"kind": "bytes", "values": ["binary-string"]}),
        ("multiple bytes values", True,
         {"kind": "bytes", "values": ["abc", "xyz"]}),
        ("bytes with null and non-ascii octets", True,
         {"kind": "bytes", "values": ["\x00\x01\xff"]}),
        ("plain text remains text", False,
         {"kind": "str", "values": ["binary-string"]}),
        ("text resembling a bytes repr is still text", False,
         {"kind": "str", "values": ["b'abc'"]}),
        ("bytes with string conversion disabled", False,
         {"kind": "bytes", "values": ["abc"], "convert_string": False}),
    ]


def observed(p):
    import pandas as pd

    if p["kind"] == "bytes":
        values = [text.encode("latin-1") for text in p["values"]]
    else:
        values = p["values"]

    frame = pd.DataFrame({"data": values})
    if "convert_string" in p:
        converted = frame.convert_dtypes(convert_string=p["convert_string"])
    else:
        converted = frame.convert_dtypes()

    # Include the value type: the buggy repr text must not compare equal to bytes.
    output = []
    for value in converted["data"].tolist():
        if isinstance(value, bytes):
            output.append(["bytes", value.hex()])
        elif isinstance(value, str):
            output.append(["str", value])
        else:
            output.append(["other", str(value)])
    return output


def expected(p):
    # The documented operation is to "Convert columns to best possible dtypes
    # using dtypes supporting pd.NA." Changing dtype must not replace values
    # with their reprs, so the original bytes or text values remain correct.
    if p["kind"] == "bytes":
        return [
            ["bytes", text.encode("latin-1").hex()]
            for text in p["values"]
        ]
    return [["str", text] for text in p["values"]]
