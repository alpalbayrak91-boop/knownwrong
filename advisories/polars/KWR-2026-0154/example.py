import polars as pl

orders = pl.DataFrame({"id": [1, 2], "status": ["open", "pending"]})
audit = pl.DataFrame({"id": [1, 2], "status": ["closed", "shut"]})
ctx = pl.SQLContext(a=orders, b=audit)
sql = "SELECT a.id, a.status AS order_status, b.status AS audit_status FROM a JOIN b ON a.id = b.id"
print(ctx.execute(sql).collect().to_dict(as_series=False))
