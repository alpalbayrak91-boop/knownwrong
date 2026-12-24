from scipy.cluster.hierarchy import dendrogram, linkage

points = [[0.0, 0.0], [0.0, 0.0], [10.0, 0.0], [10.0, 0.0]]
Z = linkage(points, method="ward")
d = dendrogram(Z, no_plot=True)
print(d["leaves_color_list"])
