import numpy as np
from scipy.spatial.distance import pdist

# presence/absence of 6 species at three sites, species weighted by how well each is surveyed
sites = np.array([[1, 0, 1, 1, 0, 0], [1, 1, 0, 1, 0, 0], [0, 1, 1, 0, 1, 1]], dtype=bool)
survey_effort = [3.0, 1.0, 1.0, 4.0, 0.5, 2.0]
print(pdist(sites, metric="sokalmichener", w=survey_effort).round(3))
