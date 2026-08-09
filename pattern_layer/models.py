"""Core data model for the pattern recognition memory layer.

The layer is built from four constructs, each answering a different question:

* :class:`Episode`     -- raw source material (a status update, a message, a doc).
* :class:`Fact`        -- a granular, time-stamped claim on a single edge
                          between two entities. Every fact traces back to the
                          episode(s) it was extracted from.
* entity summaries     -- entity-centered narratives (see
                          :meth:`pattern_layer.graph.KnowledgeGraph.summarize_entity`).
* :class:`Observation` -- durable, evidence-backed context synthesized across a
                          *cluster* of episodes, capturing structure that no
                          single fact contains.

Design modeled on the Observations context type in Zep's memory platform
(https://help.getzep.com/observations) and the open-source Graphiti temporal
knowledge graph (https://github.com/getzep/graphiti).
"""
from __future__ import annotations

import uuid as _uuid
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any, Dict, FrozenSet, List, Optional


# ---------------------------------------------------------------------------
# Entities
# ---------------------------------------------------------------------------

class EntityType(str, Enum):
    PERSON = "person"
    TEAM = "team"
    WORKSTREAM = "workstream"
    TASK = "task"


@dataclass(frozen=True)
class Entity:
    """A node in the knowledge graph: a person, team, workstream, or task."""

    name: str
    etype: EntityType

    def __str__(self) -> str:
        return self.name


# ---------------------------------------------------------------------------
# Small prose helpers (used by fact rendering and summarizers)
# ---------------------------------------------------------------------------

def smart_lower(name: str) -> str:
    """Lowercase a display name but preserve all-caps acronyms ("API")."""
    return " ".join(w if w.isupper() else w.lower() for w in name.split())


def ref(entity: Optional[Entity]) -> str:
    """Render an entity reference for prose: people by name, things with "the"."""
    if entity is None:
        return "an unknown party"
    if entity.etype is EntityType.PERSON:
        return entity.name
    return "the " + smart_lower(entity.name)


def cap_first(text: str) -> str:
    return text[:1].upper() + text[1:] if text else text


def sentence_case(name: str) -> str:
    """Sentence-case a display name, preserving acronyms: "Auth service refactor"."""
    return cap_first(smart_lower(name))


_NUMBER_WORDS = {
    1: "one", 2: "two", 3: "three", 4: "four", 5: "five",
    6: "six", 7: "seven", 8: "eight", 9: "nine",
}


def number_word(n: int) -> str:
    return _NUMBER_WORDS.get(n, str(n))


# ---------------------------------------------------------------------------
# Facts and signatures
# ---------------------------------------------------------------------------

class Predicate(str, Enum):
    """Relationship type carried by a fact edge."""

    BLOCKED_ON = "BLOCKED_ON"        # person      -> workstream
    WAITS_ON = "WAITS_ON"            # workstream  -> task/workstream
    OWNED_BY = "OWNED_BY"            # work item   -> person/team
    COMPLETED_BY = "COMPLETED_BY"    # work item   -> person/team


#: Predicates that express a dependency between work items.
DEPENDENCY_PREDICATES = {Predicate.WAITS_ON}
#: Predicates that express a person being stuck.
BLOCKER_PREDICATES = {Predicate.BLOCKED_ON}
#: Predicates that express ownership / delivery.
OWNERSHIP_PREDICATES = {Predicate.OWNED_BY, Predicate.COMPLETED_BY}


@dataclass(frozen=True, eq=False)
class Signature:
    """A fact reduced to the pair of entities it connects.

    Signatures are the unit of overlap detection between episodes. Equality is
    order-insensitive: ``(Bob, Payments Integration)`` from a BLOCKED_ON fact
    and ``(Payments Integration, Bob)`` from an OWNED_BY fact are the *same*
    signature, which is what lets an ownership mention in one conversation
    line up with a blocker mention in another.
    """

    a: str
    b: str

    @property
    def key(self) -> FrozenSet[str]:
        return frozenset((self.a, self.b))

    def __eq__(self, other: object) -> bool:
        return isinstance(other, Signature) and self.key == other.key

    def __hash__(self) -> int:
        return hash(self.key)

    def __str__(self) -> str:
        return f"({self.a}, {self.b})"


@dataclass
class Episode:
    """Raw source material ingested into the graph."""

    id: str
    author: str
    timestamp: datetime
    text: str

    def __str__(self) -> str:
        return f"[{self.id}] {self.author} @ {self.timestamp:%a %Y-%m-%d %H:%M}"


@dataclass
class Fact:
    """A specific claim connecting two entities, stored as a labeled edge.

    A fact stays ``active`` until contradicting evidence sets ``invalid_at``.
    When several episodes assert the same triple, the fact is deduplicated and
    accumulates episode references instead of being duplicated.
    """

    subject: Entity
    predicate: Predicate
    obj: Entity
    episode_ids: List[str] = field(default_factory=list)
    valid_at: Optional[datetime] = None
    invalid_at: Optional[datetime] = None
    uuid: str = field(default_factory=lambda: _uuid.uuid4().hex[:8])

    @property
    def active(self) -> bool:
        return self.invalid_at is None

    @property
    def triple(self) -> tuple:
        return (self.subject.name, self.predicate.value, self.obj.name)

    @property
    def signature(self) -> Signature:
        return Signature(self.subject.name, self.obj.name)

    @property
    def text(self) -> str:
        p = self.predicate
        if p is Predicate.BLOCKED_ON:
            return cap_first(f"{ref(self.subject)} is blocked on {ref(self.obj)}")
        if p is Predicate.WAITS_ON:
            return cap_first(f"{ref(self.subject)} is waiting on {ref(self.obj)}")
        if p is Predicate.OWNED_BY:
            return cap_first(f"{ref(self.subject)} is owned by {ref(self.obj)}")
        if p is Predicate.COMPLETED_BY:
            return cap_first(f"{ref(self.subject)} has been shipped by {ref(self.obj)}")
        return f"{self.subject} {p.value} {self.obj}"

    def __str__(self) -> str:
        return self.text


# ---------------------------------------------------------------------------
# Observations
# ---------------------------------------------------------------------------

class ObservationStatus(str, Enum):
    ACTIVE = "active"
    RETIRED = "retired"


@dataclass
class Observation:
    """Durable, evidence-backed context synthesized from a cluster of episodes.

    Observations are read-only from the outside: only the
    :class:`pattern_layer.observe.ObservationEngine` creates, regenerates, or
    retires them, because they are structural properties of the graph rendered
    as prose. Three properties distinguish them from individual facts:

    * **Cross-entity** -- synthesized across an entire cluster of entities and
      conversations, not a single edge.
    * **Evidence-backed** -- every claim traces to the facts and episodes
      recorded here.
    * **Read-only** -- they follow the evidence; when the evidence changes they
      are regenerated, and when it is contradicted they are retired.
    """

    name: str
    summary: str
    key: str                       # stable identity: the root entity of the pattern
    entities: List[str] = field(default_factory=list)
    episode_ids: List[str] = field(default_factory=list)
    fact_uuids: List[str] = field(default_factory=list)
    created_at: Optional[datetime] = None
    updated_at: Optional[datetime] = None
    version: int = 1
    status: ObservationStatus = ObservationStatus.ACTIVE
    retired_at: Optional[datetime] = None
    meta: Dict[str, Any] = field(default_factory=dict)
    uuid: str = field(default_factory=lambda: _uuid.uuid4().hex[:8])

    @property
    def active(self) -> bool:
        return self.status is ObservationStatus.ACTIVE

    def __str__(self) -> str:
        return f"{self.name}: {self.summary}"
