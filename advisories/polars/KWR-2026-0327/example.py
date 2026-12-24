import polars as pl

pad = "x" * 1024
lines = ["Name,Address,Email,Number\n"] + [
    f'"N{i:06d}","A{i:06d}:{pad}\nEND","u{i:06d}@e.com","{i:06d}"\n'
    for i in range(2003)
]
data = "".join(lines).encode("utf-8")
# Affected releases split quoted newlines at parallel chunk boundaries (>2003 rows):
print(pl.read_csv(data, n_threads=2).height)
# Workaround: force single-threaded parsing:
print(pl.read_csv(data, n_threads=1).height)
