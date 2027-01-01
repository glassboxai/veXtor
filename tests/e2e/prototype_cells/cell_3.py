# Celda 4: Módulo de Embedding de Grafos
def graph_to_embedding(graph: nx.DiGraph) -> np.ndarray:
    """Convierte un grafo en un embedding vectorial."""
    vectors = []
    for node in graph.nodes(data=True):
        label = node[1].get('label', '')
        if label: vectors.append(nlp(label).vector)
    for _, _, data in graph.edges(data=True):
        label = data.get('label', '')
        if label: vectors.append(nlp(label).vector)
    if not vectors:
        return np.zeros(nlp.vocab.vectors_length)
    return np.mean(vectors, axis=0)

def calculate_similarity(vec1: np.ndarray, vec2: np.ndarray) -> float:
    """Calcula la similitud del coseno."""
    return cosine_similarity(vec1.reshape(1, -1), vec2.reshape(1, -1))[0][0]