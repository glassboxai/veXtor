"""Semantic-guided beam-search decoding (SPEC §6, FR-DEC).

This module implements the veXtor decoding loop — Contextual Conditioning,
Intent Transformation, Candidate Simulation and Token Reinjection — against
two minimal integration protocols (`LanguageModel`, `Tokenizer`), keeping
the core independent of any LLM framework (SPEC NFR-3).
"""

from __future__ import annotations

import logging
import math
import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Protocol, runtime_checkable

import numpy as np
import numpy.typing as npt

from .embedding import GraphEmbedder, HybridGraphEmbedder, cosine_similarity
from .exceptions import (
    ConfigurationError,
    DecodingError,
    ModelContractError,
    TokenizerContractError,
)
from .extraction import GraphExtractor, RobustSpacyGraphExtractor
from .graph import KnowledgeGraph, Triplet
from .intent import FORBIDDEN_START_WORDS, transform_query_graph
from .text_semantics import (
    SpacyTextSemanticEmbedder,
    TextSemanticEmbedder,
    answer_coverage,
    continuation_novelty,
    query_evidence_relevance,
    text_alignment,
    text_evidence_precision,
)

logger = logging.getLogger("vextor")

#: Exact prompt template for Contextual Conditioning (SPEC FR-DEC-2, INV-3).
PROMPT_TEMPLATE = (
    "Instructions: Read the following text and answer the question "
    "using only the information provided.\n\n"
    "Text: {context}\n\n"
    "Question: {query}\n"
    "Answer:"
)

DEFAULT_BEAM_WIDTH = 3
"""Default number of beams kept after each pruning step (SPEC §6.2)."""

DEFAULT_MAX_NEW_TOKENS = 30
"""Default generation budget in tokens (SPEC §6.2)."""

DEFAULT_ALPHA_START = 0.3
"""Default first-step likelihood weight with text guidance (SPEC FR-DEC-4)."""

DEFAULT_ALPHA_END = 0.1
"""Default last-step likelihood weight with text guidance (SPEC FR-DEC-4)."""

GRAPH_ONLY_ALPHA_START = 0.9
"""Default first-step likelihood weight of graph-only scoring (FR-DEC-4)."""

GRAPH_ONLY_ALPHA_END = 0.2
"""Default last-step likelihood weight of graph-only scoring (FR-DEC-4)."""

DEFAULT_QUERY_WEIGHT = 0.50
"""Default weight of the query-alignment signal (SPEC FR-DEC-10)."""

DEFAULT_CONTEXT_WEIGHT = 0.25
"""Default weight of the context-alignment signal (SPEC FR-DEC-10)."""

DEFAULT_TRIPLET_SUPPORT_WEIGHT = 0.05
"""Default weight of the exact-triplet support signal (SPEC FR-DEC-10)."""

DEFAULT_EVIDENCE_PRECISION_WEIGHT = 0.20
"""Default weight of the evidence-precision signal (SPEC FR-DEC-10)."""

DEFAULT_COMPLETION_WEIGHT = 0.15
"""Default weight of the completion signal (SPEC FR-DEC-10)."""

DEFAULT_CONTINUATION_NOVELTY_WEIGHT = 0.15
"""Default penalty weight for uncovered continuation words (FR-DEC-10)."""

DEFAULT_CANDIDATE_POOL_MULTIPLIER = 4
"""Default multiple of ``beam_width`` inspected per step (SPEC FR-DEC-11)."""

DEFAULT_NO_REPEAT_NGRAM_SIZE = 3
"""Default n-gram size blocked from repeating (SPEC FR-DEC-9)."""

WEIGHT_MIN = 0.0
"""Lowest admissible weight or alpha (SPEC ERR-1)."""

WEIGHT_MAX = 1.0
"""Highest admissible weight or alpha (SPEC ERR-1)."""

MIN_NO_REPEAT_NGRAM_SIZE = 2
"""Smallest admissible repetition window (SPEC ERR-1)."""

QUERY_TEXT_WEIGHT = 0.85
"""Text-alignment share when blending with the graph query score (FR-DEC-10)."""

QUERY_GRAPH_WEIGHT = 0.15
"""Graph-similarity share when blending with the text query score (FR-DEC-10)."""

COVERAGE_BLEND_WEIGHT = 0.5
"""Weight of the evidence-coverage term in the anchored query score."""

LLM_LENGTH_EXPONENT = 0.7
"""Exponent normalizing the cumulative log-likelihood by length (FR-DEC-10)."""

PROPOSAL_LOGIT_MARGIN = 50.0
"""Logit margin below the maximum that still counts as a proposal (FR-DEC-11)."""

SOFTMAX_SCALE = 6.0
"""Temperature scale applied before the softmax over candidate logits."""


@runtime_checkable
class Tokenizer(Protocol):
    """Tokenizer integration contract (SPEC NFR-API-3).

    `decode` must skip special tokens (matching the prototype's
    ``skip_special_tokens=True``).
    """

    @property
    def eos_token_id(self) -> int:
        """Id of the end-of-sequence token."""
        ...

    def encode(self, text: str) -> list[int]:
        """Encode text to token ids. Single-character inputs such as
        ``"\\n"``, ``"."`` and ``"!"`` must yield at least one id."""
        ...

    def decode(self, token_ids: Sequence[int]) -> str:
        """Decode token ids back to text, skipping special tokens."""
        ...


@runtime_checkable
class LanguageModel(Protocol):
    """Language-model integration contract (SPEC NFR-API-3)."""

    def next_token_logits(self, input_ids: Sequence[int]) -> Sequence[float]:
        """Return next-token logits (one per vocabulary entry) conditioned
        on ``input_ids``. Length must be the full vocabulary size (ERR-3)."""
        ...


@dataclass(frozen=True)
class DecoderConfig:
    """Decoder hyperparameters (SPEC §6.2). Validation per SPEC ERR-1."""

    beam_width: int = DEFAULT_BEAM_WIDTH
    max_new_tokens: int = DEFAULT_MAX_NEW_TOKENS
    #: ``None`` selects the default of the scoring mode (SPEC FR-DEC-4).
    alpha_start: float | None = None
    alpha_end: float | None = None
    collect_trace: bool = False
    context_grounding: bool = True
    query_weight: float = DEFAULT_QUERY_WEIGHT
    context_weight: float = DEFAULT_CONTEXT_WEIGHT
    triplet_support_weight: float = DEFAULT_TRIPLET_SUPPORT_WEIGHT
    evidence_precision_weight: float = DEFAULT_EVIDENCE_PRECISION_WEIGHT
    completion_weight: float = DEFAULT_COMPLETION_WEIGHT
    continuation_novelty_weight: float = DEFAULT_CONTINUATION_NOVELTY_WEIGHT
    candidate_pool_multiplier: int = DEFAULT_CANDIDATE_POOL_MULTIPLIER
    evidence_token_injection: bool = True
    no_repeat_ngram_size: int = DEFAULT_NO_REPEAT_NGRAM_SIZE
    #: Rank finished beams with the current alpha (SPEC FR-DEC-6, ADR-0017).
    rescore_finished_beams: bool = True

    def __post_init__(self) -> None:
        """Validate every hyperparameter before any model call (SPEC ERR-1)."""
        if self.beam_width < 1:
            logger.error("config: invalid beam_width=%r", self.beam_width)
            raise ConfigurationError(f"beam_width must be >= 1, got {self.beam_width}")
        if self.max_new_tokens < 1:
            logger.error("config: invalid max_new_tokens=%r", self.max_new_tokens)
            raise ConfigurationError(
                f"max_new_tokens must be >= 1, got {self.max_new_tokens}"
            )
        for name in (
            "alpha_start",
            "alpha_end",
            "query_weight",
            "context_weight",
            "triplet_support_weight",
            "evidence_precision_weight",
            "completion_weight",
            "continuation_novelty_weight",
        ):
            value = getattr(self, name)
            if value is None and name in ("alpha_start", "alpha_end"):
                continue
            if not math.isfinite(value) or not WEIGHT_MIN <= value <= WEIGHT_MAX:
                logger.error("config: invalid %s=%r", name, value)
                raise ConfigurationError(f"{name} must be in [0, 1], got {value}")
        if self.no_repeat_ngram_size < MIN_NO_REPEAT_NGRAM_SIZE:
            logger.error(
                "config: invalid no_repeat_ngram_size=%r", self.no_repeat_ngram_size
            )
            raise ConfigurationError(
                "no_repeat_ngram_size must be >= 2, "
                f"got {self.no_repeat_ngram_size}"
            )
        if self.candidate_pool_multiplier < 1:
            logger.error(
                "config: invalid candidate_pool_multiplier=%r",
                self.candidate_pool_multiplier,
            )
            raise ConfigurationError(
                "candidate_pool_multiplier must be >= 1, "
                f"got {self.candidate_pool_multiplier}"
            )
        logger.debug("config: validated %r", self)

    def alpha_range(self, text_guidance: bool) -> tuple[float, float]:
        """Resolve the first and last alpha for a scoring mode (FR-DEC-4)."""
        start, end = (
            (DEFAULT_ALPHA_START, DEFAULT_ALPHA_END)
            if text_guidance
            else (GRAPH_ONLY_ALPHA_START, GRAPH_ONLY_ALPHA_END)
        )
        return (
            start if self.alpha_start is None else self.alpha_start,
            end if self.alpha_end is None else self.alpha_end,
        )


@dataclass(frozen=True)
class CandidateTrace:
    """One examined candidate token within a beam expansion."""

    token: str
    logprob: float
    filtered: bool
    filter_reason: str | None
    logical_score: float | None
    new_score: float | None
    query_score: float | None = None
    context_score: float | None = None
    soft_support_score: float | None = None
    evidence_precision_score: float | None = None
    completion_score: float | None = None
    incremental_novelty_score: float | None = None
    evidence_injected: bool = False


@dataclass(frozen=True)
class StepTrace:
    """Trace of one decoding step (SPEC NFR-API-4)."""

    step: int
    alpha: float
    candidates: tuple[CandidateTrace, ...]
    winning_texts: tuple[str, ...]
    winning_scores: tuple[float, ...]


@dataclass(frozen=True)
class GenerationResult:
    """Result of guided decoding. ``text`` is the generated answer."""

    text: str
    trace: tuple[StepTrace, ...] | None = field(default=None)
    query_score: float | None = None
    context_score: float | None = None
    soft_support_score: float | None = None
    evidence_precision_score: float | None = None
    completion_score: float | None = None
    incremental_novelty_score: float | None = None

    def __str__(self) -> str:
        """Return the generated answer text."""
        return self.text


@dataclass(frozen=True)
class _EvidenceUnit:
    """One softly weighted context sentence (SPEC FR-DEC-1/2)."""

    text: str
    embedding: npt.NDArray[np.floating]
    triplets: frozenset[Triplet]
    relevance: float


@dataclass(frozen=True)
class _TextScores:
    """Text-level ranking signals for one candidate or for the final answer.

    Produced by :meth:`VextorDecoder._text_scores` so the per-candidate
    simulation and the final-answer report share one implementation
    (SPEC FR-DEC-10).
    """

    query_score: float
    context_score: float
    soft_support_score: float
    evidence_precision_score: float
    completion_score: float
    incremental_novelty_score: float


class VextorDecoder:
    """Neuro-symbolic guided decoder (SPEC §6).

    Wraps any language model/tokenizer pair satisfying the integration
    protocols. The extractor and embedder default to the spaCy-based
    reference components and are dependency-injectable (SPEC NFR-API-5).
    """

    def __init__(
        self,
        model: LanguageModel,
        tokenizer: Tokenizer,
        extractor: GraphExtractor | None = None,
        embedder: GraphEmbedder | None = None,
        text_embedder: TextSemanticEmbedder | None = None,
    ) -> None:
        """Wire the decoder to a model/tokenizer pair and optional components.

        Defaults: :class:`RobustSpacyGraphExtractor` (v2 default, ADR-0005),
        :class:`HybridGraphEmbedder` (v4 default, ADR-0007) and a
        :class:`SpacyTextSemanticEmbedder` sharing the extractor's pipeline
        when one is available (NFR-API-5).
        """
        self._model = model
        self._tokenizer = tokenizer
        if extractor is None:
            extractor = RobustSpacyGraphExtractor()
        if embedder is None:
            embedder = HybridGraphEmbedder()
        self._extractor = extractor
        self._embedder = embedder
        if text_embedder is None:
            nlp = getattr(extractor, "nlp", None)
            if nlp is not None:
                text_embedder = SpacyTextSemanticEmbedder(nlp)
        self._text_embedder = text_embedder
        self._stop_token_ids = self._resolve_stop_tokens(tokenizer)
        logger.debug(
            "decoder: ready (extractor=%s, embedder=%s, text_embedder=%s, stop_ids=%s)",
            type(self._extractor).__name__,
            type(self._embedder).__name__,
            type(self._text_embedder).__name__ if self._text_embedder else None,
            sorted(self._stop_token_ids),
        )

    @staticmethod
    def _resolve_stop_tokens(tokenizer: Tokenizer) -> frozenset[int]:
        """Resolve punctuation ids needed by text-aware termination (FR-DEC-5)."""
        stop_ids = {tokenizer.eos_token_id}
        for literal in (".", "!"):
            encoded = tokenizer.encode(literal)
            if not encoded:
                logger.error(
                    "decoder: tokenizer.encode(%r) returned no ids (SPEC ERR-2)", literal
                )
                raise TokenizerContractError(
                    f"tokenizer.encode({literal!r}) returned no token ids; "
                    "the contract requires at least one (SPEC ERR-2)"
                )
            stop_ids.add(encoded[0])
        logger.debug("decoder: resolved stop token ids %s", sorted(stop_ids))
        return frozenset(stop_ids)

    def _is_terminal_sequence(self, sequence: Sequence[int]) -> bool:
        """Whether a decoded sequence ends a sentence (SPEC FR-DEC-5)."""
        if not sequence:
            return False
        if sequence[-1] == self._tokenizer.eos_token_id:
            return True
        text = self._tokenizer.decode(sequence).rstrip()
        if text.endswith("!"):
            return True
        if not text.endswith("."):
            return False
        # A single leading digit before a period is a decimal/version prefix
        # (``2.`` → ``2.0``), unlike a multi-digit date such as ``2024.``.
        return re.search(r"(?<![\d.])\d\.$", text) is None

    def _text_scores(
        self,
        text: str,
        graph: KnowledgeGraph,
        sequence: Sequence[int],
        query: str,
        query_text_embedding: npt.NDArray[np.floating],
        target_graph: KnowledgeGraph,
        graph_query_score: float,
        evidence_units: tuple[_EvidenceUnit, ...],
        anchor_unit: _EvidenceUnit | None,
    ) -> _TextScores:
        """Score ``text`` against the query and the soft evidence units.

        Shared by the per-candidate simulation and the final-answer report so
        both use exactly the same ranking signals (SPEC FR-DEC-10).
        """
        assert self._text_embedder is not None
        text_embedding = self._text_embedder.embed(text)
        text_query_score = text_alignment(text, text_embedding, query, query_text_embedding)
        if graph.number_of_edges and target_graph.number_of_edges:
            query_score = (
                QUERY_TEXT_WEIGHT * text_query_score
                + QUERY_GRAPH_WEIGHT * max(0.0, graph_query_score)
            )
        else:
            query_score = text_query_score
        context_score = sum(
            unit.relevance * text_alignment(text, text_embedding, unit.text, unit.embedding)
            for unit in evidence_units
        )
        if anchor_unit is not None:
            coverage = answer_coverage(text, query, anchor_unit.text)
            query_score = (
                COVERAGE_BLEND_WEIGHT * query_score
                + (1.0 - COVERAGE_BLEND_WEIGHT) * coverage
            )
            evidence_precision_score = text_evidence_precision(
                text, text_embedding, anchor_unit.text, anchor_unit.embedding
            )
            incremental_novelty_score = continuation_novelty(text, anchor_unit.text)
            completion_score = (
                evidence_precision_score * coverage
                if self._is_terminal_sequence(sequence)
                else 0.0
            )
        else:
            evidence_precision_score = 0.0
            completion_score = 0.0
            incremental_novelty_score = 0.0
        triplets = graph.triplets
        soft_support_score = (
            sum(
                unit.relevance
                * (sum(triplet in unit.triplets for triplet in triplets) / len(triplets))
                for unit in evidence_units
            )
            if triplets
            else 0.0
        )
        return _TextScores(
            query_score=query_score,
            context_score=context_score,
            soft_support_score=soft_support_score,
            evidence_precision_score=evidence_precision_score,
            completion_score=completion_score,
            incremental_novelty_score=incremental_novelty_score,
        )

    def build_prompt(self, context: str, query: str) -> str:
        """Render the exact Contextual Conditioning prompt (FR-DEC-2)."""
        prompt = PROMPT_TEMPLATE.format(context=context, query=query)
        logger.debug("decoder: prompt built (%d characters)", len(prompt))
        return prompt

    def generate(
        self,
        context: str,
        query: str,
        config: DecoderConfig | None = None,
    ) -> GenerationResult:
        """Run guided beam-search decoding and return the best answer.

        Implements SPEC FR-DEC-1 … FR-DEC-14. Deterministic for a
        deterministic model (NFR-1).
        """
        config = config if config is not None else DecoderConfig()
        logger.debug(
            "decoder: generate start (context=%d chars, query=%d chars, "
            "beam_width=%d, max_new_tokens=%d, context_grounding=%s)",
            len(context),
            len(query),
            config.beam_width,
            config.max_new_tokens,
            config.context_grounding,
        )

        # FR-DEC-1: intent analysis.
        target_graph = transform_query_graph(self._extractor.extract(query))
        target_embedding = self._embedder.embed(target_graph)
        logger.debug("target graph: %s", target_graph)
        logger.debug(
            "decoder: target embedding ready (dim=%d, edges=%d)",
            int(np.asarray(target_embedding).size),
            target_graph.number_of_edges,
        )

        # FR-DEC2-1: derive all context signals once before bounded candidate
        # simulations. Text evidence is primary; triplets are residual only.
        context_triplets: frozenset[Triplet] = frozenset()
        context_embedding: npt.NDArray[np.floating] | None = None
        evidence_units: tuple[_EvidenceUnit, ...] = ()
        anchor_unit: _EvidenceUnit | None = None
        anchor_token_ids: tuple[int, ...] = ()
        query_text_embedding: npt.NDArray[np.floating] | None = None
        use_local_text = config.context_grounding and self._text_embedder is not None
        if config.context_grounding:
            context_graph = self._extractor.extract(context)
            context_triplets = frozenset(context_graph.triplets)
            context_embedding = self._embedder.embed(context_graph)
            logger.debug("context graph: %s", context_graph)
            if self._text_embedder is not None:
                query_text_embedding = self._text_embedder.embed(query)
                raw_units: list[tuple[str, npt.NDArray[np.floating], frozenset[Triplet], float]] = []
                for unit_text in self._text_embedder.units(context):
                    unit_embedding = self._text_embedder.embed(unit_text)
                    unit_graph = self._extractor.extract(unit_text)
                    raw_units.append(
                        (
                            unit_text,
                            unit_embedding,
                            frozenset(unit_graph.triplets),
                            text_alignment(
                                query, query_text_embedding, unit_text, unit_embedding
                            ),
                        )
                    )
                relevances = _softmax_weights(query_evidence_relevance(
                    query, query_text_embedding,
                    [entry[0] for entry in raw_units], [entry[1] for entry in raw_units],
                    getattr(self._text_embedder, "query_focus", lambda _: "")(query),
                ))
                evidence_units = tuple(
                    _EvidenceUnit(text, embedding, triplets, relevance)
                    for (text, embedding, triplets, _), relevance in zip(
                        raw_units, relevances, strict=True
                    )
                )
                if evidence_units:
                    anchor_unit = max(evidence_units, key=lambda unit: unit.relevance)
                    anchor_token_ids = tuple(self._tokenizer.encode(f" {anchor_unit.text}"))
                    logger.debug(
                        "decoder: anchor unit selected (relevance=%.4f, tokens=%d): %r",
                        anchor_unit.relevance,
                        len(anchor_token_ids),
                        anchor_unit.text,
                    )
                logger.debug(
                    "decoder: %d evidence units, %d context triplets, local_text=%s",
                    len(evidence_units),
                    len(context_triplets),
                    use_local_text,
                )

        # FR-DEC-2: contextual conditioning.
        prompt_ids = self._tokenizer.encode(self.build_prompt(context, query))
        logger.debug("decoder: prompt encoded to %d token ids", len(prompt_ids))

        # FR-DEC-3: generated ids, LLM accumulation, current rank, and the
        # semantic potential behind that rank.
        beams: list[tuple[tuple[int, ...], float, float, float]] = [((), 0.0, 0.0, 0.0)]

        trace_steps: list[StepTrace] = []
        alpha_start, alpha_end = config.alpha_range(use_local_text)

        for step in range(config.max_new_tokens):
            # FR-DEC-4: alpha schedule.
            progress = (
                step / (config.max_new_tokens - 1) if config.max_new_tokens > 1 else 1
            )
            alpha = alpha_start - (alpha_start - alpha_end) * progress
            logger.debug(
                "decoder: step %d/%d alpha=%.4f beams=%d",
                step,
                config.max_new_tokens,
                alpha,
                len(beams),
            )

            all_candidates: list[tuple[tuple[int, ...], float, float, float]] = []
            step_candidates: list[CandidateTrace] = []

            for generated_seq, llm_total, score, semantic in beams:
                # FR-DEC-6: finished beams are carried over unchanged.
                if self._is_terminal_sequence(generated_seq):
                    if config.rescore_finished_beams and use_local_text:
                        score = _potential_score(alpha, llm_total, len(generated_seq), semantic)
                    all_candidates.append((generated_seq, llm_total, score, semantic))
                    continue

                # FR-DEC-7: candidate proposal over the full-vocabulary softmax.
                logits = np.asarray(
                    self._model.next_token_logits(prompt_ids + list(generated_seq)),
                    dtype=np.float64,
                )
                if logits.size == 0:
                    logger.error("decoder: model returned empty logits (SPEC ERR-3)")
                    raise ModelContractError(
                        "model returned an empty logits vector (SPEC ERR-3)"
                    )
                log_probs = logits - _logsumexp(logits)
                candidate_limit = config.beam_width * config.candidate_pool_multiplier
                k_to_check = candidate_limit
                top_indices = np.argsort(-log_probs, kind="stable")[:k_to_check]
                candidate_ids = [int(token_id) for token_id in top_indices]
                anchor_next_token_id: int | None = None
                if config.evidence_token_injection:
                    anchor_next_token_id = _next_anchor_token(
                        generated_seq, anchor_token_ids, self._tokenizer
                    )
                    if anchor_next_token_id is not None and anchor_next_token_id not in candidate_ids:
                        candidate_ids.append(anchor_next_token_id)
                proposal_floor = float(np.max(log_probs)) - PROPOSAL_LOGIT_MARGIN

                valid_candidates_in_beam = 0
                for token_id in candidate_ids:
                    evidence_injected = (
                        anchor_next_token_id is not None
                        and token_id == anchor_next_token_id
                        and token_id not in top_indices
                    )
                    if valid_candidates_in_beam >= candidate_limit and not evidence_injected:
                        break

                    llm_score = float(log_probs[token_id])
                    # Avoid expanding numerical floor entries used by simple
                    # adapters and deterministic test doubles to denote an
                    # absent proposal. Their relative likelihood is too small
                    # to constitute an LLM candidate, even in a wider pool.
                    if llm_score < proposal_floor and not evidence_injected:
                        continue
                    decoded_token = self._tokenizer.decode([token_id])

                    # FR-DEC-8: step-0 start filter.
                    if step == 0:
                        clean_token = decoded_token.strip().lower()
                        if clean_token in FORBIDDEN_START_WORDS:
                            logger.debug(
                                "decoder: step 0 filtered forbidden start word %r",
                                decoded_token,
                            )
                            step_candidates.append(
                                CandidateTrace(decoded_token, llm_score, True,
                                               "forbidden_start_word", None, None)
                            )
                            continue
                        if not clean_token:
                            logger.debug(
                                "decoder: step 0 filtered empty token %r", decoded_token
                            )
                            step_candidates.append(
                                CandidateTrace(decoded_token, llm_score, True,
                                               "empty_token", None, None)
                            )
                            continue

                    # FR-DEC-9: simulation — hypothetical graph and logical score.
                    hypothetical_seq = (*generated_seq, token_id)
                    if _repeats_final_ngram(hypothetical_seq, config.no_repeat_ngram_size):
                        logger.debug(
                            "decoder: filtered repeated %d-gram at token %r",
                            config.no_repeat_ngram_size,
                            decoded_token,
                        )
                        step_candidates.append(
                            CandidateTrace(
                                decoded_token, llm_score, True, "repeated_ngram", None, None
                            )
                        )
                        continue
                    hypothetical_text = self._tokenizer.decode(hypothetical_seq)
                    hypothetical_graph = self._extractor.extract(hypothetical_text)
                    hypothetical_embedding = self._embedder.embed(hypothetical_graph)
                    graph_query_score = cosine_similarity(
                        hypothetical_embedding, target_embedding
                    )

                    context_score: float | None = None
                    soft_support_score: float | None = None
                    evidence_precision_score: float | None = None
                    completion_score: float | None = None
                    incremental_novelty_score: float | None = None
                    query_score = graph_query_score
                    if use_local_text and query_text_embedding is not None:
                        scores = self._text_scores(
                            hypothetical_text,
                            hypothetical_graph,
                            hypothetical_seq,
                            query,
                            query_text_embedding,
                            target_graph,
                            graph_query_score,
                            evidence_units,
                            anchor_unit,
                        )
                        query_score = scores.query_score
                        context_score = scores.context_score
                        soft_support_score = scores.soft_support_score
                        evidence_precision_score = scores.evidence_precision_score
                        completion_score = scores.completion_score
                        incremental_novelty_score = scores.incremental_novelty_score
                    elif config.context_grounding:
                        triplets = hypothetical_graph.triplets
                        assert context_embedding is not None
                        context_score = cosine_similarity(
                            hypothetical_embedding, context_embedding
                        )
                        if triplets:
                            supported = sum(
                                triplet in context_triplets for triplet in triplets
                            )
                            soft_support_score = supported / len(triplets)
                        else:
                            soft_support_score = 0.0

                    # FR-DEC-10: current semantic potential, never a filter.
                    semantic_score = config.query_weight * query_score
                    if context_score is not None and soft_support_score is not None:
                        semantic_score = (
                            semantic_score
                            + config.context_weight * context_score
                            + config.triplet_support_weight * soft_support_score
                        )
                        if evidence_precision_score is not None:
                            semantic_score += (
                                config.evidence_precision_weight * evidence_precision_score
                            )
                        if completion_score is not None:
                            semantic_score += config.completion_weight * completion_score
                        if incremental_novelty_score is not None:
                            semantic_score -= (
                                config.continuation_novelty_weight * incremental_novelty_score
                            )
                    new_llm_total = llm_total + llm_score
                    if use_local_text:
                        new_score = _potential_score(
                            alpha, new_llm_total, len(hypothetical_seq), semantic_score
                        )
                    else:
                        # Keep graph-only injected test doubles and legacy compatibility
                        # behavior stable when no text representation is available.
                        new_score = score + (
                            alpha * llm_score + (1 - alpha) * semantic_score
                        )
                    step_candidates.append(
                        CandidateTrace(decoded_token, llm_score, False, None,
                                       query_score, new_score, query_score,
                                       context_score, soft_support_score, evidence_precision_score,
                                       completion_score, incremental_novelty_score, evidence_injected)
                    )
                    all_candidates.append(
                        (hypothetical_seq, new_llm_total, new_score, semantic_score)
                    )
                    valid_candidates_in_beam += 1

            # FR-DEC-12: state-space pruning / token reinjection (stable sort).
            ordered = sorted(all_candidates, key=lambda c: c[2], reverse=True)
            beams = ordered[: config.beam_width]
            logger.debug(
                "decoder: step %d pruned %d candidates to %d beams "
                "(valid=%d, filtered=%d)",
                step,
                len(all_candidates),
                len(beams),
                valid_candidates_in_beam,
                len(step_candidates) - valid_candidates_in_beam,
            )
            for rank, (sequence, _, beam_score, _) in enumerate(beams):
                logger.debug(
                    "decoder: step %d beam %d score=%.6f text=%r",
                    step,
                    rank,
                    beam_score,
                    self._tokenizer.decode(sequence),
                )

            if config.collect_trace:
                trace_steps.append(
                    StepTrace(
                        step=step,
                        alpha=alpha,
                        candidates=tuple(step_candidates),
                        winning_texts=tuple(
                            self._tokenizer.decode(seq) for seq, _, _, _ in beams
                        ),
                        winning_scores=tuple(score for _, _, score, _ in beams),
                    )
                )

            # FR-DEC-13: early stop. A beam counts as finished when it ends
            # in a stop token; an empty beam does not block termination
            # (prototype semantics: only non-empty, non-stop beams do).
            if all(
                not seq or self._is_terminal_sequence(seq) for seq, _, _, _ in beams
            ):
                logger.debug("decoder: early stop at step %d (all beams terminal)", step)
                break

        if not beams:
            # The prototype fails here with a bare IndexError; production
            # raises a descriptive error instead (SPEC ERR-5, DISC-014).
            logger.error("decoder: beam search exhausted with no surviving candidate")
            raise DecodingError(
                "beam search exhausted: no candidate survived the step-0 "
                "filters; consider relaxing alpha_start or the forbidden "
                "start-word set"
            )

        # FR-DEC-14: decode the best beam.
        text = self._tokenizer.decode(beams[0][0])
        final_graph = self._extractor.extract(text)
        final_embedding = self._embedder.embed(final_graph)
        final_graph_query_score = cosine_similarity(final_embedding, target_embedding)
        final_query_score = final_graph_query_score
        final_context_score: float | None = None
        final_soft_support_score: float | None = None
        final_evidence_precision_score: float | None = None
        final_completion_score: float | None = None
        final_incremental_novelty_score: float | None = None
        if use_local_text and query_text_embedding is not None:
            final_scores = self._text_scores(
                text,
                final_graph,
                beams[0][0],
                query,
                query_text_embedding,
                target_graph,
                final_graph_query_score,
                evidence_units,
                anchor_unit,
            )
            final_query_score = final_scores.query_score
            final_context_score = final_scores.context_score
            final_soft_support_score = final_scores.soft_support_score
            final_evidence_precision_score = final_scores.evidence_precision_score
            final_completion_score = final_scores.completion_score
            final_incremental_novelty_score = final_scores.incremental_novelty_score
        elif context_embedding is not None:
            final_context_score = cosine_similarity(final_embedding, context_embedding)
            triplets = final_graph.triplets
            final_soft_support_score = (
                sum(triplet in context_triplets for triplet in triplets) / len(triplets)
                if triplets
                else 0.0
            )
        logger.debug(
            "decoder: generate done (text=%r, query_score=%.4f, context_score=%s, "
            "soft_support=%s, evidence_precision=%s, completion=%s, novelty=%s)",
            text,
            final_query_score,
            final_context_score,
            final_soft_support_score,
            final_evidence_precision_score,
            final_completion_score,
            final_incremental_novelty_score,
        )
        return GenerationResult(
            text=text,
            trace=tuple(trace_steps) if config.collect_trace else None,
            query_score=final_query_score,
            context_score=final_context_score,
            soft_support_score=final_soft_support_score,
            evidence_precision_score=final_evidence_precision_score,
            completion_score=final_completion_score,
            incremental_novelty_score=final_incremental_novelty_score,
        )


def _potential_score(
    alpha: float, llm_total: float, length: int, semantic_score: float
) -> float:
    """Length-normalized likelihood blended with semantics (SPEC FR-DEC-10)."""
    normalized_llm: float = llm_total / length**LLM_LENGTH_EXPONENT
    return alpha * normalized_llm + (1 - alpha) * semantic_score


def _logsumexp(x: npt.NDArray[np.floating]) -> float:
    """Numerically stable ``log(sum(exp(x)))`` over a 1-D array."""
    m = float(np.max(x))
    return m + math.log(float(np.sum(np.exp(x - m))))


def _softmax_weights(values: Sequence[float]) -> tuple[float, ...]:
    """Stable soft evidence weighting; an empty context has no units."""
    if not values:
        return ()
    array = np.asarray(values, dtype=np.float64)
    scaled = SOFTMAX_SCALE * (array - float(np.max(array)))
    weights = np.exp(scaled)
    weights /= np.sum(weights)
    return tuple(float(weight) for weight in weights)


_ALIGNMENT_FUNCTION_WORDS = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "for",
        "from",
        "in",
        "is",
        "it",
        "of",
        "on",
        "or",
        "that",
        "the",
        "this",
        "to",
        "was",
        "were",
        "with",
    }
)


def _next_anchor_token(
    generated_sequence: Sequence[int],
    anchor_token_ids: Sequence[int],
    tokenizer: Tokenizer,
) -> int | None:
    """Return one anchor continuation for an exact or content-fragment match.

    The exact token-prefix path preserves v10.0 behavior.  Otherwise, this
    finds an ordered content suffix in the anchor, including a unique single
    word after at least two generated content words. It intentionally does not use
    extraction, embeddings, or a semantic threshold: alignment merely makes
    one ordinary LLM-scored proposal available (SPEC FR-DEC-11A).
    """
    if len(generated_sequence) >= len(anchor_token_ids):
        exact_next: int | None = None
    elif tuple(generated_sequence) == tuple(anchor_token_ids[: len(generated_sequence)]):
        exact_next = anchor_token_ids[len(generated_sequence)]
    else:
        exact_next = None
    if exact_next is not None:
        return exact_next

    generated_terms = _content_terms_with_positions(generated_sequence, tokenizer)
    anchor_terms = _content_terms_with_positions(anchor_token_ids, tokenizer)
    max_length = min(len(generated_terms), len(anchor_terms))
    for length in range(max_length, 0, -1):
        suffix = tuple(term for term, _ in generated_terms[-length:])
        if length == 1 and (
            len(generated_terms) < 2
            or sum(term == suffix[0] for term, _ in anchor_terms) != 1
        ):
            continue
        for start in range(len(anchor_terms) - length + 1):
            fragment = tuple(term for term, _ in anchor_terms[start : start + length])
            if suffix != fragment:
                continue
            final_anchor_position = anchor_terms[start + length - 1][1]
            next_position = final_anchor_position + 1
            # Consume already generated trailing function/numeric tokens;
            # never propose the beginning of a version or preposition twice.
            generated_end = generated_terms[-1][1] + 1
            tail = re.sub(r"\s+", "", tokenizer.decode(generated_sequence[generated_end:])).casefold()
            if tail and not any(character.isalpha() for character in tail):
                tail = ""
            consumed = ""
            while len(consumed) < len(tail) and next_position < len(anchor_token_ids):
                consumed += re.sub(r"\s+", "", tokenizer.decode([anchor_token_ids[next_position]])).casefold()
                next_position += 1
            if consumed != tail:
                continue
            if next_position < len(anchor_token_ids):
                return anchor_token_ids[next_position]
    return None


def _content_terms_with_positions(
    token_ids: Sequence[int], tokenizer: Tokenizer
) -> tuple[tuple[str, int], ...]:
    """Reconstruct alphabetic words and map their ends to tokenizer positions."""
    if not token_ids:
        return ()
    text = tokenizer.decode(token_ids).casefold()
    boundaries = [len(tokenizer.decode(token_ids[: i + 1])) for i in range(len(token_ids))]
    return tuple(
        (match.group(), next(i for i, end in enumerate(boundaries) if end >= match.end()))
        for match in re.finditer(r"[^\W\d_]+", text)
        if match.group() not in _ALIGNMENT_FUNCTION_WORDS
    )


def _repeats_final_ngram(sequence: Sequence[int], size: int) -> bool:
    """Whether the final generated n-gram appeared earlier in the beam."""
    if len(sequence) < size * 2:
        return False
    final = tuple(sequence[-size:])
    return any(tuple(sequence[i : i + size]) == final for i in range(len(sequence) - size))
