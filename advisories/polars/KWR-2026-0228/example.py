import polars as pl

cars = pl.DataFrame({
    "year": [1970, 1970, 1970, 1970],
    "origin": ["EU", "EU", "JP", "JP"],
    "model": ["vw", "peugeot", "toyota", "datsun"],
    "weight": [1835, 2672, 2372, 2130],
})
heaviest = cars.pivot(on="origin", index="year", values="model", aggregate_function=pl.element().top_k_by(by="weight", k=1).first())
print(heaviest.to_dict(as_series=False))
