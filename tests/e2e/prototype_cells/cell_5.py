# Celda 4.5 (CORREGIDA): Módulo de Transformación de Intenciones v2

def transform_query_graph_v2(graph: nx.DiGraph) -> nx.DiGraph:
    """
    Transforma el grafo de una pregunta en un grafo de respuesta objetivo
    reconstruyendo el grafo con nuevos identificadores de nodo.
    """
    transformed_graph = nx.DiGraph()

    placeholder_map = {
        "who": "person",
        "whom": "person", # Añadimos 'whom'
        "where": "location",
        "when": "date",
        "what": "concept"
    }

    # 1. Mapear nodos antiguos a nuevos (si es necesario)
    node_mapping = {}
    for node, data in graph.nodes(data=True):
        label = data.get('label', '').lower()
        if label in placeholder_map:
            new_label = placeholder_map[label]
            print(f"  [Transformación Lógica]: Nodo '{label}' será reemplazado por '{new_label}'")
            # El nuevo identificador y la nueva etiqueta serán el placeholder
            node_mapping[node] = new_label
        else:
            # Si no es un nodo a transformar, el mapeo es a sí mismo
            node_mapping[node] = node

    # 2. Añadir los nodos transformados al nuevo grafo
    for old_node, new_node_id in node_mapping.items():
        transformed_graph.add_node(new_node_id, label=new_node_id)

    # 3. Añadir las aristas usando los nuevos identificadores de nodo
    for u, v, data in graph.edges(data=True):
        new_u = node_mapping[u]
        new_v = node_mapping[v]
        edge_label = data.get('label', '?')
        transformed_graph.add_edge(new_u, new_v, label=edge_label)

    return transformed_graph