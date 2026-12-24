"""polars write_csv and sink_csv accumulate scientific float text when decimal_comma=True and float_precision=None."""


def cases():
    return [
        ("three Float64 values, semicolon separator", True,
         {"op": "write_csv", "dtype": "Float64", "cols": {"a": [1.5, 2.5, 3.5]},
          "sci": True, "comma": True, "prec": None, "sep": ";"}),
        ("Float32 with tab separator and middle null", True,
         {"op": "write_csv", "dtype": "Float32", "cols": {"a": [1.5, None, 3.5]},
          "sci": True, "comma": True, "prec": None, "sep": "\t"}),
        ("sink_csv two columns, pipe separator", True,
         {"op": "sink_csv", "dtype": "Float64", "cols": {"a": [1.5, 2.5], "b": [10.0, 20.0]},
          "sci": True, "comma": True, "prec": None, "sep": "|"}),
        ("explicit float_precision avoids bug", False,
         {"op": "write_csv", "dtype": "Float64", "cols": {"a": [1.5, 2.5, 3.5]},
          "sci": True, "comma": True, "prec": 2, "sep": ";"}),
        ("scientific only, no decimal_comma", False,
         {"op": "write_csv", "dtype": "Float64", "cols": {"a": [1.5, 2.5, 3.5]},
          "sci": True, "comma": False, "prec": None, "sep": ";"}),
        ("decimal_comma only, no float_scientific", False,
         {"op": "write_csv", "dtype": "Float64", "cols": {"a": [1.5, 2.5, 3.5]},
          "sci": False, "comma": True, "prec": None, "sep": ";"}),
        ("only one non-null float row", False,
         {"op": "write_csv", "dtype": "Float64", "cols": {"a": [1.5, None]},
          "sci": True, "comma": True, "prec": None, "sep": ";"}),
    ]


def observed(p):
    import io
    import polars as pl

    dtype = getattr(pl, p["dtype"])
    df = pl.DataFrame({k: pl.Series(v, dtype=dtype) for k, v in p["cols"].items()})
    kwargs = dict(
        float_scientific=p["sci"],
        decimal_comma=p["comma"],
        float_precision=p["prec"],
        separator=p["sep"],
    )
    if p["op"] == "sink_csv":
        buf = io.BytesIO()
        df.lazy().sink_csv(buf, **kwargs)
        return buf.getvalue().decode()
    return df.write_csv(**kwargs)


def _fmt_float(value, sci, prec):
    if value is None:
        return ""
    if prec is not None:
        if sci:
            mant, exp = f"{value:.{prec}e}".split("e")
            return f"{mant}e{int(exp)}"
        return f"{value:.{prec}f}"
    if value == 0:
        return "0e0" if sci else "0"
    if not sci:
        text = repr(float(value))
        return text[:-2] if text.endswith(".0") else text
    sign = "-" if value < 0 else ""
    text = repr(float(abs(value))).lower()
    mantissa, marker, exponent_text = text.partition("e")
    exponent = int(exponent_text) if marker else 0
    whole, _, fraction = mantissa.partition(".")
    digits = whole + fraction
    first = next(i for i, digit in enumerate(digits) if digit != "0")
    exponent += len(whole) - first - 1
    digits = digits[first:].rstrip("0")
    mantissa = digits[0] + ("." + digits[1:] if len(digits) > 1 else "")
    return sign + mantissa + "e" + str(exponent)


def expected(p):
    names = list(p["cols"])
    row_count = len(p["cols"][names[0]])
    lines = [p["sep"].join(names)]
    for i in range(row_count):
        fields = []
        for name in names:
            v = p["cols"][name][i]
            if p["dtype"] == "Int64":
                text = "" if v is None else str(v)
            else:
                text = _fmt_float(v, p["sci"], p["prec"])
                if p["comma"]:
                    text = text.replace(".", ",")
            fields.append(text)
        lines.append(p["sep"].join(fields))
    return "\n".join(lines) + "\n"
