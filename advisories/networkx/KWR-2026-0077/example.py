import networkx as nx

# who sends mail to whom in a small team
mail = {"Ana": ["Ben", "Dora", "Finn", "Gail"], "Ben": ["Cem", "Hugo"], "Cem": ["Ana", "Emil"], "Dora": ["Cem", "Emil", "Finn"],
        "Emil": ["Cem"], "Finn": ["Emil", "Hugo"], "Gail": ["Finn"]}
G = nx.DiGraph(mail)
print(f"degree assortativity: {nx.degree_assortativity_coefficient(G):.2f}")
