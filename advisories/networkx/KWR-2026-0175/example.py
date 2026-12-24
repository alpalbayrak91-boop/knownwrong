import networkx as nx
from networkx.algorithms.isomorphism import ISMAGS, categorical_node_match

glycine = nx.Graph([("N1", "C2"), ("C2", "C3"), ("C3", "O4"), ("C3", "O5")])
acid = nx.Graph([("Oa", "C"), ("C", "Ob")])
for molecule in (glycine, acid):
    for atom in molecule:
        molecule.nodes[atom]["element"] = atom[0]

search = ISMAGS(glycine, acid, node_match=categorical_node_match("element", None))
print("acid groups:", len(list(search.find_isomorphisms())))
