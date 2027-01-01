# Celda 3: Módulo de Extracción Lógica y Visualización
def text_to_graph(text: str) -> nx.DiGraph:
    """Analiza un texto y extrae una representación de grafo de conocimiento simple."""
    doc = nlp(text)
    graph = nx.DiGraph()
    for token in doc:
        if token.pos_ == "VERB" and token.dep_ != "aux":
            verb = token.lemma_
            subjects = [child.lemma_ for child in token.children if child.dep_ in ("nsubj", "nsubjpass")]
            objects = [child.lemma_ for child in token.children if child.dep_ in ("dobj", "pobj", "attr")]
            for subj in subjects:
                for obj in objects:
                    graph.add_node(subj, label=subj)
                    graph.add_node(obj, label=obj)
                    graph.add_edge(subj, obj, label=verb)
    return graph

def format_graph_as_string(graph: nx.DiGraph) -> str:
    """Convierte un grafo en un string legible USANDO LAS ETIQUETAS de los nodos."""
    if graph.number_of_edges() == 0:
        return "[Grafo Vacío]"

    triplets = []
    # Mapeamos identificadores de nodo a sus etiquetas para la impresión
    node_labels = {node: data.get('label', str(node)) for node, data in graph.nodes(data=True)}

    for u, v, data in graph.edges(data=True):
        u_label = node_labels.get(u, str(u))
        v_label = node_labels.get(v, str(v))
        edge_label = data.get('label', '?')
        triplets.append(f"({u_label})-[{edge_label}]->({v_label})")
    return "; ".join(triplets)