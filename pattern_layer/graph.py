"""Temporal knowledge graph: entities, facts, and episodes.

The graph stores what a memory system knows. Facts are deduplicated (a triple
asserted by several episodes accumulates episode references), timestamped, and
invalidated -- never deleted -- when contradicting evidence arrives, so the
graph always reflects the current state of what is known while keeping full
provenance.

It also implements the *retrieval baseline*: a lexical fact search that stands
in for tuned semantic retrieval. The point of the demo is that no amount of
retrieval tuning surfaces structure that was never stored as a discrete piece
of content; that gap is closed by :mod:`pattern_layer.observe`.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Dict, List, Tuple

from .extract import ExtractionResult, RuleBasedExtractor
from .models import (
    BLOCKER_PREDICATES,
    DEPENDENCY_PREDICATES,
    Entity,
    Episode,
    Fact,
    Predicate,
    Signature,
    ref,
    cap_first,
)

# ---------------------------------------------------------------------------
# Lexical search helpers (deterministic stand-in for semantic retrieval)
# ---------------------------------------------------------------------------

_STOPWORDS = {
    "the", "a", "an", "is", "are", "am", "was", "were", "be", "been", "being",
    "on", "of", "to", "in", "for", "and", "or", "it", "its", "this", "that",
    "what", "which", "who", "whom", "whose", "with", "by", "from", "at", "as",
    "we", "our", "you", "your", "i", "my", "me", "they", "their", "them",
    "should", "would", "could", "do", "does", "did", "has", "have", "had",
    "will", "can", "cannot", "not", "no", "so", "but", "if", "then", "than",
    "how", "why", "when", "where",
}

_INTENT_BLOCK_STEMS = {"block", "blocker", "stuck", "stall", "wait"}


def _stem(token: str) -> str:
    if len(token) > 4 and token.endswith("ing"):
        return token[:-3]
    if len(token) > 3 and token.endswith("ed"):
        return token[:-2]
    if len(token) > 3 and token.endswith("s") and not token.endswith("ss"):
        return token[:-1]
    return token


def tokenize(text: str) -> set:
    tokens = re.findall(r"[a-z0-9]+", text.lower())
    return {_stem(t) for t in tokens if t not in _STOPWORDS}


@dataclass
class AppliedChanges:
    """What one episode did to the graph (for logging and inspection)."""

    added: List[Fact] = field(default_factory=list)
    merged: List[Fact] = field(default_factory=list)
    invalidated: List[Fact] = field(default_factory=list)


@dataclass
class ScoredFact:
    fact: Fact
    score: float


class KnowledgeGraph:
    """Entities, deduplicated facts, and raw episodes for one graph scope.

    A graph can be scoped to a single user or shared across a team; this demo
    uses one shared project graph that many people's updates flow into.
    """

    def __init__(self, graph_id: str) -> None:
        self.graph_id = graph_id
        self.entities: Dict[str, Entity] = {}
        self.facts: List[Fact] = []
        self.episodes: Dict[str, Episode] = {}
        self._active_by_triple: Dict[Tuple[str, str, str], Fact] = {}

    # -- ingestion ----------------------------------------------------------

    def add_episode(self, episode: Episode,
                    extractor: RuleBasedExtractor) -> AppliedChanges:
        """Ingest one episode: store it, extract facts, apply invalidations."""
        self.episodes[episode.id] = episode
        return self.apply(episode, extractor.extract(episode))

    def apply(self, episode: Episode, result: ExtractionResult) -> AppliedChanges:
        changes = AppliedChanges()

        # Invalidations first: new evidence contradicts old claims.
        for matcher in result.invalidations:
            for fact in self.facts:
                if fact.active and matcher.matches(*fact.triple):
                    fact.invalid_at = episode.timestamp
                    del self._active_by_triple[fact.triple]
                    changes.invalidated.append(fact)

        # Then additions, deduplicating against still-active facts.
        for subject, predicate, obj in result.triples:
            self.entities.setdefault(subject.name, subject)
            self.entities.setdefault(obj.name, obj)
            key = (subject.name, predicate.value, obj.name)
            existing = self._active_by_triple.get(key)
            if existing is not None:
                if episode.id not in existing.episode_ids:
                    existing.episode_ids.append(episode.id)
                    changes.merged.append(existing)
                continue
            fact = Fact(subject=subject, predicate=predicate, obj=obj,
                        episode_ids=[episode.id], valid_at=episode.timestamp)
            self.facts.append(fact)
            self._active_by_triple[key] = fact
            changes.added.append(fact)

        return changes

    # -- accessors ----------------------------------------------------------

    def active_facts(self) -> List[Fact]:
        return [f for f in self.facts if f.active]

    def episodes_chronological(self) -> List[Episode]:
        return sorted(self.episodes.values(), key=lambda e: (e.timestamp, e.id))

    def signatures_by_episode(self) -> Dict[str, List[Signature]]:
        """Reduce every *active* fact to its signature, grouped by episode.

        This is stage one of pattern detection: each episode becomes the set
        of entity-pair relationships it referenced.
        """
        by_episode: Dict[str, List[Signature]] = {}
        for fact in self.active_facts():
            sig = fact.signature
            for ep_id in fact.episode_ids:
                sigs = by_episode.setdefault(ep_id, [])
                if sig not in sigs:
                    sigs.append(sig)
        return by_episode

    # -- retrieval baseline -------------------------------------------------

    def search_facts(self, query: str, limit: int = 10,
                     active_only: bool = True) -> List[ScoredFact]:
        """Lexical fact retrieval with a mild boost for blocker-intent queries.

        Deliberately simple: it reliably returns the *right individual facts*
        while remaining structurally blind, which is exactly the failure mode
        the pattern layer addresses.
        """
        q_tokens = tokenize(query)
        block_intent = bool(q_tokens & _INTENT_BLOCK_STEMS)
        scored: List[ScoredFact] = []
        for fact in self.facts:
            if active_only and not fact.active:
                continue
            score = float(len(q_tokens & tokenize(fact.text)))
            if block_intent:
                if fact.predicate in BLOCKER_PREDICATES:
                    score += 1.0
                elif fact.predicate in DEPENDENCY_PREDICATES:
                    score += 1.25
            if score > 0:
                scored.append(ScoredFact(fact=fact, score=round(score, 2)))
        scored.sort(key=lambda s: -s.score)  # stable: ties keep insertion order
        return scored[:limit]

    # -- entity summaries ---------------------------------------------------

    def summarize_entity(self, name: str) -> str:
        """Entity-centered narrative built from the node's active facts."""
        entity = self.entities.get(name)
        if entity is None:
            return f"{name}: unknown entity."
        parts: List[str] = []
        waited_on_by: List[str] = []
        for fact in self.active_facts():
            if fact.subject == entity:
                if fact.predicate is Predicate.BLOCKED_ON:
                    parts.append(f"currently blocked on {ref(fact.obj)}")
                elif fact.predicate is Predicate.WAITS_ON:
                    parts.append(f"waiting on {ref(fact.obj)}")
                elif fact.predicate is Predicate.OWNED_BY:
                    parts.append(f"owned by {ref(fact.obj)}")
                elif fact.predicate is Predicate.COMPLETED_BY:
                    parts.append(f"shipped by {ref(fact.obj)}")
            elif fact.obj == entity:
                if fact.predicate is Predicate.WAITS_ON:
                    waited_on_by.append(ref(fact.subject))
                elif fact.predicate is Predicate.OWNED_BY:
                    parts.append(f"owns {ref(fact.subject)}")
                elif fact.predicate is Predicate.COMPLETED_BY:
                    parts.append(f"shipped {ref(fact.subject)}")
                elif fact.predicate is Predicate.BLOCKED_ON:
                    parts.append(f"blocking {ref(fact.subject)}")
        if waited_on_by:
            parts.append(f"waited on by {', '.join(waited_on_by)}")
        body = "; ".join(parts) if parts else "no active facts"
        return f"{entity.name} ({entity.etype.value}): {cap_first(body)}."
