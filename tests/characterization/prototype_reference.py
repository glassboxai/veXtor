"""Faithful transcription of the veXtor prototype (`_bootstrap/prototype/veXtor.ipynb`).

This module is the executable reference for characterization (golden-master)
testing. It preserves the prototype's *observable behavior* exactly — including
quirks — so that the production implementation in `src/vextor/` can be proven
equivalent.

Source mapping:
  - ``text_to_graph`` / ``enhanced_text_to_graph``   <- notebook cells 2 & 4
  - ``format_graph_as_string``                        <- notebook cell 2
  - ``graph_to_embedding`` / ``calculate_similarity`` <- notebook cell 3
  - ``transform_query_graph_v2``                      <- notebook cell 5
  - ``FORBIDDEN_START_WORDS``                         <- notebook cell 6
  - ``logical_beam_search_decoder_rag_debug``         <- notebook cell 7
      (transcribed from torch/tensors to the plain ``LanguageModel`` /
      ``Tokenizer`` protocol used by the production package; every algorithmic
      detail — ordering, filtering, scoring, stop logic — is preserved)

Do not "improve" this file. If the prototype changes, re-transcribe it.
"""

from __future__ import annotations

import math
from typing import Protocol, Sequence

import networkx as nx
import numpy as np
import spacy
from sklearn.metrics.pairwise import cosine_similarity

nlp = spacy.load("en_core_web_md")


# ---------------------------------------------------------------------------
# Notebook cell 6: forbidden start words (verbatim)
# ---------------------------------------------------------------------------
FORBIDDEN_START_WORDS = {
    'what', 'why', 'how', 'who', 'where', 'when', 'which',
    'is', 'are', 'was', 'were', 'do', 'did', 'does',
    'would', 'will', 'have', 'has', 'had', 'should', 'could', 'can', 'may', 'might',
    'and'
}


# ---------------------------------------------------------------------------
# Notebook cell 4: enhanced extractor (verbatim logic)
# ---------------------------------------------------------------------------
def enhanced_text_to_graph(text: str) -> nx.DiGraph:
    """Analiza texto y extrae un grafo de conocimiento manejando voz activa,
    voz pasiva y relaciones de atributo."""
    doc = nlp(text)
    graph = nx.DiGraph()

    for token in doc:
        # Patron 1: Voz Activa (SVO - Sujeto-Verbo-Objeto)
        if "subj" in token.dep_ and token.head.pos_ == "VERB":
            subj = token.lemma_
            verb = token.head.lemma_
            for child in token.head.children:
                if "obj" in child.dep_:
                    obj = child.lemma_
                    graph.add_node(subj, label=subj)
                    graph.add_node(obj, label=obj)
                    graph.add_edge(subj, obj, label=verb)

        # Patron 2: Voz Pasiva (Objeto-Verbo-Agente)
        if token.dep_ == "nsubjpass" and token.head.pos_ == "VERB":
            obj = token.lemma_
            verb = token.head.lemma_
            for child in token.head.children:
                if child.dep_ == "agent":
                    for agent_child in child.children:
                        if agent_child.dep_ == "pobj":
                            subj = agent_child.lemma_
                            graph.add_node(subj, label=subj)
                            graph.add_node(obj, label=obj)
                            graph.add_edge(subj, obj, label=verb)

        # Patron 3: Atributos (Sujeto-es-Atributo)
        if token.dep_ == "attr" and "subj" in token.head.head.dep_:
            verb = token.head.lemma_
            attr = token.lemma_
            for potential_subj in token.head.children:
                if "subj" in potential_subj.dep_:
                    subj = potential_subj.lemma_
                    graph.add_node(subj, label=subj)
                    graph.add_node(attr, label=attr)
                    graph.add_edge(subj, attr, label=verb)

    return graph


# ---------------------------------------------------------------------------
# Notebook cell 2: graph formatting (verbatim logic)
# ---------------------------------------------------------------------------
def format_graph_as_string(graph: nx.DiGraph) -> str:
    """Convierte un grafo en un string legible USANDO LAS ETIQUETAS de los nodos."""
    if graph.number_of_edges() == 0:
        return "[Grafo Vacío]"

    triplets = []
    node_labels = {node: data.get('label', str(node)) for node, data in graph.nodes(data=True)}

    for u, v, data in graph.edges(data=True):
        u_label = node_labels.get(u, str(u))
        v_label = node_labels.get(v, str(v))
        edge_label = data.get('label', '?')
        triplets.append(f"({u_label})-[{edge_label}]->({v_label})")
    return "; ".join(triplets)


# ---------------------------------------------------------------------------
# Notebook cell 3: graph embedding + similarity (verbatim logic)
# ---------------------------------------------------------------------------
def graph_to_embedding(graph: nx.DiGraph) -> np.ndarray:
    """Convierte un grafo en un embedding vectorial."""
    vectors = []
    for node in graph.nodes(data=True):
        label = node[1].get('label', '')
        if label:
            vectors.append(nlp(label).vector)
    for _, _, data in graph.edges(data=True):
        label = data.get('label', '')
        if label:
            vectors.append(nlp(label).vector)
    if not vectors:
        return np.zeros(nlp.vocab.vectors_length)
    return np.mean(vectors, axis=0)


def calculate_similarity(vec1: np.ndarray, vec2: np.ndarray) -> float:
    """Calcula la similitud del coseno."""
    return cosine_similarity(vec1.reshape(1, -1), vec2.reshape(1, -1))[0][0]


# ---------------------------------------------------------------------------
# Notebook cell 5: intent transformation (verbatim logic)
# ---------------------------------------------------------------------------
def transform_query_graph_v2(graph: nx.DiGraph) -> nx.DiGraph:
    """Transforma el grafo de una pregunta en un grafo de respuesta objetivo
    reconstruyendo el grafo con nuevos identificadores de nodo."""
    transformed_graph = nx.DiGraph()

    placeholder_map = {
        "who": "person",
        "whom": "person",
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
            node_mapping[node] = new_label
        else:
            node_mapping[node] = node

    # 2. Anadir los nodos transformados al nuevo grafo
    for old_node, new_node_id in node_mapping.items():
        transformed_graph.add_node(new_node_id, label=new_node_id)

    # 3. Anadir las aristas usando los nuevos identificadores de nodo
    for u, v, data in graph.edges(data=True):
        new_u = node_mapping[u]
        new_v = node_mapping[v]
        edge_label = data.get('label', '?')
        transformed_graph.add_edge(new_u, new_v, label=edge_label)

    return transformed_graph


# ---------------------------------------------------------------------------
# Notebook cell 7: RAG decoder — faithful transcription onto plain protocols.
#
# The prototype uses torch tensors and a Hugging Face model/tokenizer; here the
# identical algorithm is expressed against the minimal protocol below so it can
# be driven by a scripted (deterministic) language model in tests.
# ---------------------------------------------------------------------------


class ReferenceTokenizer(Protocol):
    @property
    def eos_token_id(self) -> int: ...
    def encode(self, text: str) -> list[int]: ...
    def decode(self, token_ids: Sequence[int]) -> str: ...


class ReferenceLanguageModel(Protocol):
    def next_token_logits(self, input_ids: Sequence[int]) -> Sequence[float]: ...


def logical_beam_search_decoder_rag(
    context: str,
    query: str,
    model: ReferenceLanguageModel,
    tokenizer: ReferenceTokenizer,
    beam_width: int = 3,
    max_new_tokens: int = 30,
    alpha_start: float = 0.9,
    alpha_end: float = 0.2,
) -> str:
    """Line-faithful port of `logical_beam_search_decoder_rag_debug` (cell 7),
    minus debug printing."""

    # 1. Intent Analysis
    initial_graph = enhanced_text_to_graph(query)
    target_graph = transform_query_graph_v2(initial_graph)
    target_embedding = graph_to_embedding(target_graph)

    # 2. Prompt Construction
    rag_prompt = (
        "Instructions: Read the following text and answer the question using only the information provided.\n\n"
        f"Text: {context}\n\n"
        f"Question: {query}\n"
        "Answer:"
    )

    prompt_ids = tokenizer.encode(rag_prompt)

    # Initialization: (sequence of generated token ids, accumulated score)
    beams: list[tuple[list[int], float]] = [([], 0.0)]

    # Stop tokens: Period, question mark, exclamation, EOS, and NEWLINE
    stop_tokens_ids = {
        tokenizer.eos_token_id,
        tokenizer.encode('\n')[0],
        tokenizer.encode('.')[0],
        tokenizer.encode('!')[0],
    }

    for step in range(max_new_tokens):
        progress = step / (max_new_tokens - 1) if max_new_tokens > 1 else 1
        current_alpha = alpha_start - (alpha_start - alpha_end) * progress

        all_candidates: list[tuple[list[int], float]] = []

        # Iterate over each living "beam"
        for generated_seq, score in beams:

            # Stop check
            if len(generated_seq) > 0:
                last_token_id = generated_seq[-1]
                if last_token_id in stop_tokens_ids:
                    # If already finished, keep it as is
                    all_candidates.append((generated_seq, score))
                    continue

            # Inference
            input_ids = prompt_ids + generated_seq
            logits = np.asarray(model.next_token_logits(input_ids), dtype=np.float64)

            # LLM Top K
            k_to_check = beam_width * 3
            log_probs = logits - _logsumexp(logits)
            top_indices = np.argsort(-log_probs, kind="stable")[:k_to_check]

            valid_candidates_in_beam = 0

            for i in range(k_to_check):
                if valid_candidates_in_beam >= beam_width:
                    break

                token_id = int(top_indices[i])
                llm_score = float(log_probs[token_id])
                decoded_token = tokenizer.decode([token_id])

                # Start filter (Only at step 0)
                if step == 0:
                    clean_token = decoded_token.strip().lower()
                    if clean_token in FORBIDDEN_START_WORDS:
                        continue
                    token_repr = decoded_token.replace('\n', '\\n')
                    if not clean_token and token_repr.strip() == "":
                        continue

                # Simulation
                hypothetical_generated_seq = generated_seq + [token_id]
                hypothetical_text = tokenizer.decode(hypothetical_generated_seq)

                # Graph Extraction
                hypothetical_graph = enhanced_text_to_graph(hypothetical_text)

                # Embedding and Similarity
                hypothetical_embedding = graph_to_embedding(hypothetical_graph)
                logical_score = calculate_similarity(hypothetical_embedding, target_embedding)

                # Final Score
                new_score = score + (current_alpha * llm_score + (1 - current_alpha) * logical_score)

                all_candidates.append((hypothetical_generated_seq, new_score))
                valid_candidates_in_beam += 1

        # Selection of the best
        ordered_candidates = sorted(all_candidates, key=lambda x: x[1], reverse=True)
        beams = ordered_candidates[:beam_width]

        all_finished = True
        for seq, _sc in beams:
            if len(seq) > 0:
                last_id = seq[-1]
                if last_id not in stop_tokens_ids:
                    all_finished = False

        if all_finished:
            break

    best_generated_seq = beams[0][0]
    return tokenizer.decode(best_generated_seq)


def _logsumexp(x: np.ndarray) -> float:
    m = float(np.max(x))
    return m + math.log(float(np.sum(np.exp(x - m))))
