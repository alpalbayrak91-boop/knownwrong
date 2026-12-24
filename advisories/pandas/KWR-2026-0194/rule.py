import random


def sample(rng: random.Random):
    container = rng.choice(["df", "series"])
    kind = rng.choice(["bytes", "bytes", "str", "mixed"])
    n = rng.randint(1, 4)
    if kind == "bytes":
        values = [rng.choice(["abc", "xyz", "", "raw\x00\xff", "hello"]) for _ in range(n)]
        if rng.random() < 0.35:
            values.insert(rng.randrange(len(values) + 1), None)
    elif kind == "str":
        values = [rng.choice(["abc", "b'abc'", "hello", ""]) for _ in range(n)]
        if rng.random() < 0.3:
            values.insert(rng.randrange(len(values) + 1), None)
    else:
        values = [["bytes", rng.choice(["abc", "xyz"])], ["str", rng.choice(["abc", "xyz"])]]
        if rng.random() < 0.5:
            values.append(["bytes", "foo"])
    return {
        "container": container,
        "kind": kind,
        "values": values,
        "convert_string": rng.choice([True, True, False]),
        "infer_objects": rng.choice([True, False]),
    }


def applies(p):
    if not p["convert_string"] or p["kind"] != "bytes":
        return False
    return any(v is not None for v in p["values"])


def workaround(p):
    import pandas as pd

    if p["kind"] == "bytes":
        values = [None if v is None else v.encode("latin-1") for v in p["values"]]
    elif p["kind"] == "mixed":
        values = [v.encode("latin-1") if t == "bytes" else v for t, v in p["values"]]
    else:
        values = list(p["values"])

    if p["container"] == "df":
        converted = pd.DataFrame({"data": values}).convert_dtypes(
            infer_objects=p["infer_objects"], convert_string=False
        )["data"]
    else:
        converted = pd.Series(values).convert_dtypes(
            infer_objects=p["infer_objects"], convert_string=False
        )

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
