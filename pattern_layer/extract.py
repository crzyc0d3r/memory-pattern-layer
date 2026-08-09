"""Deterministic episode -> facts extraction.

Production memory systems use an LLM for this step. This module uses a small
rule grammar over an explicit entity registry instead, for two reasons:

1. The tutorial point lives *downstream* of extraction: the clustering that
   detects cross-conversation patterns is deterministic graph topology, and a
   model never decides what gets grouped. Keeping extraction deterministic too
   makes the whole demo reproducible offline.
2. It keeps the project runnable with zero API keys and zero dependencies.

The extractor emits two kinds of output per episode:

* triples ``(subject, predicate, object)`` to add as facts, and
* :class:`InvalidateWhere` matchers that mark existing facts as no longer
  valid (e.g. "the auth service refactor has shipped" retires every
  ``WAITS_ON`` edge that points at it).
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

from .models import Entity, EntityType, Episode, Predicate

# ---------------------------------------------------------------------------
# Entity registry
# ---------------------------------------------------------------------------

#: Canonical entities with lowercase aliases, longest alias matched first.
DEFAULT_REGISTRY: List[Tuple[str, EntityType, Tuple[str, ...]]] = [
    ("Alice", EntityType.PERSON, ("alice",)),
    ("Bob", EntityType.PERSON, ("bob",)),
    ("Clara", EntityType.PERSON, ("clara",)),
    ("Dana", EntityType.PERSON, ("dana",)),
    ("Backend Team", EntityType.TEAM, ("backend team",)),
    ("API Migration", EntityType.WORKSTREAM, ("api migration",)),
    ("Payments Integration", EntityType.WORKSTREAM,
     ("payments integration", "payment integration")),
    ("Checkout Flow", EntityType.WORKSTREAM, ("checkout flow",)),
    ("Auth Service Refactor", EntityType.TASK,
     ("auth service refactor", "auth service")),
]


@dataclass
class InvalidateWhere:
    """Matcher for facts that new evidence contradicts.

    ``None`` fields are wildcards; a fact matches when every non-``None``
    field matches.
    """

    predicate: Predicate
    subject: Optional[str] = None
    obj: Optional[str] = None

    def matches(self, subject: str, predicate: str, obj: str) -> bool:
        # ``predicate`` arrives as the string from ``Fact.triple``; Predicate
        # is a str-enum, so equality comparison is the right check here.
        if predicate != self.predicate:
            return False
        if self.subject is not None and self.subject != subject:
            return False
        if self.obj is not None and self.obj != obj:
            return False
        return True


@dataclass
class ExtractionResult:
    triples: List[Tuple[Entity, Predicate, Entity]] = field(default_factory=list)
    invalidations: List[InvalidateWhere] = field(default_factory=list)


_SENTENCE_SPLIT = re.compile(r"[.!?]+\s*")

# Relation patterns, applied per sentence in order. Group text is resolved
# against the registry; a rule only fires when its spans resolve to entities.
_P_ROOT_CAUSE = re.compile(
    r"the (.+?) (?:cannot|can't) move forward because the (.+?) is not ready")
_P_BLOCKED = re.compile(r"the (.+?) (?:is|are|remains) (?:blocked|stalled)\b")
_P_WS_WAITS = re.compile(r"the (.+?) is (?:still )?waiting on the (.+?)(?=[.,]|$)")
_P_I_WAIT = re.compile(r"\bi am (?:also )?waiting on the (.+?)(?=,| which| from|[.]|$)")
_P_WHICH_OWNER = re.compile(r"which is owned by the (.+?)(?=[.,]|$)")
_P_FROM_OWNER = re.compile(r"\bfrom the (.+?)(?=[.,]|$)")
_P_BELONGS = re.compile(r"belongs to (.+?)(?=[.,]|$)")
_P_SHIPPED = re.compile(r"the (.+?) has shipped the (.+?)(?=[.,]|$)")
_P_UNBLOCKED = re.compile(r"the (.+?) is no longer blocked\b")
_P_RESUMED = re.compile(r"the (.+?) is (?:moving again|back in progress)\b")
_P_OWN_REMAINING = re.compile(r"\bi own the remaining work\b")


class RuleBasedExtractor:
    """Turns an :class:`Episode` into fact triples and invalidation matchers."""

    def __init__(self, registry=None) -> None:
        registry = registry if registry is not None else DEFAULT_REGISTRY
        self.entities = {name: Entity(name, etype) for name, etype, _ in registry}
        # alias -> canonical entity, longest aliases first for greedy matching
        self._aliases = sorted(
            ((alias, self.entities[name])
             for name, _etype, aliases in registry for alias in aliases),
            key=lambda item: -len(item[0]),
        )

    # -- helpers ------------------------------------------------------------

    def resolve(self, span: str) -> Optional[Entity]:
        """Resolve a captured text span to a registered entity (or ``None``)."""
        span = span.strip().lower()
        for alias, entity in self._aliases:
            if alias in span:
                return entity
        return None

    # -- extraction ---------------------------------------------------------

    def extract(self, episode: Episode) -> ExtractionResult:
        result = ExtractionResult()
        author = self.resolve(episode.author)
        text = episode.text.lower().replace("’", "'")

        last_blocked_ws: Optional[Entity] = None   # most recent stuck workstream
        last_task: Optional[Entity] = None         # most recent dependency target

        def add(subject, predicate, obj) -> None:
            if subject is not None and obj is not None and subject != obj:
                result.triples.append((subject, predicate, obj))

        for sentence in _SENTENCE_SPLIT.split(text):
            if not sentence.strip():
                continue

            m = _P_ROOT_CAUSE.search(sentence)
            if m:
                ws, dep = self.resolve(m.group(1)), self.resolve(m.group(2))
                if ws and dep:
                    add(author, Predicate.BLOCKED_ON, ws)
                    add(ws, Predicate.WAITS_ON, dep)
                    last_blocked_ws, last_task = ws, dep
                continue

            m = _P_BLOCKED.search(sentence)
            if m:
                ws = self.resolve(m.group(1))
                if ws:
                    add(author, Predicate.BLOCKED_ON, ws)
                    last_blocked_ws = ws

            m = _P_WS_WAITS.search(sentence)
            if m:
                ws, dep = self.resolve(m.group(1)), self.resolve(m.group(2))
                if ws and dep:
                    add(author, Predicate.BLOCKED_ON, ws)
                    add(ws, Predicate.WAITS_ON, dep)
                    last_blocked_ws, last_task = ws, dep

            m = _P_I_WAIT.search(sentence)
            if m:
                dep = self.resolve(m.group(1))
                if dep:
                    add(last_blocked_ws, Predicate.WAITS_ON, dep)
                    last_task = dep

            m = _P_WHICH_OWNER.search(sentence) or _P_FROM_OWNER.search(sentence)
            if m:
                owner = self.resolve(m.group(1))
                if owner and last_task:
                    add(last_task, Predicate.OWNED_BY, owner)

            m = _P_BELONGS.search(sentence)
            if m:
                owner = self.resolve(m.group(1))
                if owner and last_task:
                    add(last_task, Predicate.OWNED_BY, owner)

            m = _P_SHIPPED.search(sentence)
            if m:
                team, task = self.resolve(m.group(1)), self.resolve(m.group(2))
                if team and task:
                    add(task, Predicate.COMPLETED_BY, team)
                    result.invalidations.append(
                        InvalidateWhere(Predicate.WAITS_ON, obj=task.name))
                    last_task = task

            m = _P_UNBLOCKED.search(sentence) or _P_RESUMED.search(sentence)
            if m:
                ws = self.resolve(m.group(1))
                if ws:
                    result.invalidations.append(
                        InvalidateWhere(Predicate.BLOCKED_ON, obj=ws.name))
                    result.invalidations.append(
                        InvalidateWhere(Predicate.WAITS_ON, subject=ws.name))
                    last_blocked_ws = ws

            if _P_OWN_REMAINING.search(sentence) and author and last_blocked_ws:
                add(last_blocked_ws, Predicate.OWNED_BY, author)

        return result
