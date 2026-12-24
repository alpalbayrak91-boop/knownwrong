from scipy.stats import hypergeom

population = 390_000
successes = 370_000
draws = 12_000
print("hypergeom.mean:", hypergeom.mean(population, successes, draws))
