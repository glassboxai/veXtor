"""veXtor — neuro-symbolic semantic guidance for autoregressive LLMs.

veXtor wraps a frozen language model and guides token selection at
inference time: it extracts a knowledge graph from the user's query,
transforms interrogative placeholders into ontological classes, and scores
candidate continuations by a hybrid of model log-probability and semantic
similarity to the target graph — pruning the beam-search state space at
every step (token reinjection). Part of The Glass Box AI Project.

Public API (SPEC §7, NFR-API-1):
"""

from .decoding import (
    PROMPT_TEMPLATE,
    CandidateTrace,
    DecoderConfig,
    GenerationResult,
    LanguageModel,
    StepTrace,
    Tokenizer,
    VextorDecoder,
)
from .embedding import (
    GraphEmbedder,
    HybridGraphEmbedder,
    SpacyCentroidEmbedder,
    WLGraphEmbedder,
    cosine_similarity,
)
from .exceptions import (
    ConfigurationError,
    DecodingError,
    ModelContractError,
    TokenizerContractError,
    VextorError,
)
from .extraction import GraphExtractor, RobustSpacyGraphExtractor, SpacyGraphExtractor
from .graph import EMPTY_GRAPH_MARKER, KnowledgeGraph, Triplet, format_graph_as_string
from .intent import FORBIDDEN_START_WORDS, PLACEHOLDER_MAP, transform_query_graph

__version__ = "11.1.0"

__all__ = [
    "EMPTY_GRAPH_MARKER",
    "FORBIDDEN_START_WORDS",
    "PLACEHOLDER_MAP",
    "PROMPT_TEMPLATE",
    "CandidateTrace",
    "ConfigurationError",
    "DecoderConfig",
    "DecodingError",
    "GenerationResult",
    "GraphEmbedder",
    "GraphExtractor",
    "HybridGraphEmbedder",
    "KnowledgeGraph",
    "LanguageModel",
    "ModelContractError",
    "RobustSpacyGraphExtractor",
    "SpacyCentroidEmbedder",
    "SpacyGraphExtractor",
    "StepTrace",
    "Tokenizer",
    "TokenizerContractError",
    "Triplet",
    "VextorDecoder",
    "VextorError",
    "WLGraphEmbedder",
    "cosine_similarity",
    "format_graph_as_string",
    "transform_query_graph",
]
