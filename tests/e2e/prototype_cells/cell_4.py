# Celda 3 (MEJORADA): Extractor Lógico Avanzado

def enhanced_text_to_graph(text: str) -> nx.DiGraph:
    """
    Analiza texto y extrae un grafo de conocimiento manejando voz activa,
    voz pasiva y relaciones de atributo.
    """
    doc = nlp(text)
    graph = nx.DiGraph()

    for token in doc:
        # Patrón 1: Voz Activa (SVO - Sujeto-Verbo-Objeto)
        if "subj" in token.dep_ and token.head.pos_ == "VERB":
            subj = token.lemma_
            verb = token.head.lemma_
            for child in token.head.children:
                if "obj" in child.dep_:
                    obj = child.lemma_
                    graph.add_node(subj, label=subj)
                    graph.add_node(obj, label=obj)
                    graph.add_edge(subj, obj, label=verb)

        # Patrón 2: Voz Pasiva (Objeto-Verbo-Agente)
        # Ejemplo: "The theory was developed by Einstein"
        if token.dep_ == "nsubjpass" and token.head.pos_ == "VERB":
            # 'theory' es el nsubjpass de 'developed'
            obj = token.lemma_
            verb = token.head.lemma_
            # Buscamos el agente introducido por "by"
            for child in token.head.children:
                if child.dep_ == "agent":
                    for agent_child in child.children:
                        if agent_child.dep_ == "pobj": # pobj = Object of Preposition
                            # 'Einstein' es el pobj de 'by'
                            subj = agent_child.lemma_
                            graph.add_node(subj, label=subj)
                            graph.add_node(obj, label=obj)
                            graph.add_edge(subj, obj, label=verb)

        # Patrón 3: Atributos (Sujeto-es-Atributo)
        # Ejemplo: "Einstein was a physicist"
        if token.dep_ == "attr" and "subj" in token.head.head.dep_:
            # 'physicist' es el attr, su head es 'was', el head de 'was' es el verbo principal
            # y el sujeto de ese verbo es lo que buscamos. Es un poco enrevesado.
            # Una forma más simple es buscar un sujeto y un atributo del mismo verbo.
            verb = token.head.lemma_ # 'be'
            attr = token.lemma_
            for potential_subj in token.head.children:
                if "subj" in potential_subj.dep_:
                    subj = potential_subj.lemma_
                    graph.add_node(subj, label=subj)
                    graph.add_node(attr, label=attr)
                    graph.add_edge(subj, attr, label=verb)

    return graph