"""The observation engine: a two-stage pattern recognition pipeline.

Stage 1 (deterministic): reduce facts to signatures, build the episode graph,
take connected components (:mod:`pattern_layer.cluster`), and analyze each
component's dependency chain to find the root blocker. The model never decides
what gets grouped.

Stage 2 (prose): a summarizer turns the detected structure into a name and
summary (:mod:`pattern_layer.summarize`).

The engine also owns the observation lifecycle, which is why observations are
read-only everywhere else:

* new conversations that fit an existing observation cause it to be
  **regenerated** with the new evidence merged in;
* contradicting evidence causes the old observation to be **retired**;
* the graph always reflects the current state of what is known.

In production this runs as a background process that periodically checks for
newly ingested conversations once the graph has settled; here it is invoked
explicitly via :meth:`ObservationEngine.run`.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Dict, List, Optional, Tuple

from .cluster import Cluster, detect_clusters
from .graph import KnowledgeGraph
from .models import (
    BLOCKER_PREDICATES,
    DEPENDENCY_PREDICATES,
    Entity,
    Episode,
    Observation,
    ObservationStatus,
    OWNERSHIP_PREDICATES,
    ref,
)
from .summarize import TemplateSummarizer


@dataclass
class Evidence:
    """What the summarizer is allowed to see: structure plus provenance."""

    entities: List[str] = field(default_factory=list)
    episodes: List[Episode] = field(default_factory=list)      # chronological
    relationship_types: List[str] = field(default_factory=list)
    fact_uuids: List[str] = field(default_factory=list)
    fact_texts: List[str] = field(default_factory=list)


@dataclass
class ChainAnalysis:
    """Structural reading of a cluster's dependency chain."""

    root: Entity
    owner: Optional[Entity]
    direct: List[Entity] = field(default_factory=list)
    downstream: List[Tuple[Entity, Entity]] = field(default_factory=list)
    cleared: List[Entity] = field(default_factory=list)
    blocked_people: Dict[str, Entity] = field(default_factory=dict)


def analyze_cluster(cluster: Cluster) -> Optional[ChainAnalysis]:
    """Follow WAITS_ON edges to the sink of the chain -- the root blocker.

    The chain the algorithm follows and the dependency chain in the project
    are the same structure: the root is found by walking exactly the kind of
    transitive link the episode graph was built to expose.
    """
    dep: Dict[str, Entity] = {}                 # subject -> what it waits on
    rev: Dict[str, List[Entity]] = {}           # target  -> who waits on it
    nodes: Dict[str, Entity] = {}
    for fact in cluster.facts:
        if fact.predicate in DEPENDENCY_PREDICATES:
            dep[fact.subject.name] = fact.obj
            rev.setdefault(fact.obj.name, []).append(fact.subject)
            nodes[fact.subject.name] = fact.subject
            nodes[fact.obj.name] = fact.obj
    if not dep:
        return None

    def reverse_reach(name: str) -> List[Entity]:
        seen, order, frontier = {name}, [], [name]
        while frontier:
            nxt = []
            for target in frontier:
                for waiter in sorted(rev.get(target, []), key=lambda e: e.name):
                    if waiter.name not in seen:
                        seen.add(waiter.name)
                        order.append(waiter)
                        nxt.append(waiter.name)
            frontier = nxt
        return order

    sinks = [nodes[n] for n in rev if n not in dep]
    if not sinks:                               # cycle; fall back to any target
        sinks = [nodes[n] for n in rev]
    root = sorted(sinks, key=lambda e: (-len(reverse_reach(e.name)), e.name))[0]

    direct = sorted(rev.get(root.name, []), key=lambda e: e.name)
    cleared = reverse_reach(root.name)
    downstream = [(node, dep[node.name]) for node in cleared if node not in direct]

    blocked_people = {
        fact.obj.name: fact.subject
        for fact in cluster.facts if fact.predicate in BLOCKER_PREDICATES
    }
    owner = next(
        (fact.obj for fact in cluster.facts
         if fact.predicate in OWNERSHIP_PREDICATES
         and fact.subject.name == root.name),
        None,
    )
    return ChainAnalysis(root=root, owner=owner, direct=direct,
                         downstream=downstream, cleared=cleared,
                         blocked_people=blocked_people)


@dataclass
class RunReport:
    created: List[Observation] = field(default_factory=list)
    regenerated: List[Observation] = field(default_factory=list)
    retired: List[Observation] = field(default_factory=list)
    unchanged: List[Observation] = field(default_factory=list)
    clusters: List[Cluster] = field(default_factory=list)
    candidates: List[Cluster] = field(default_factory=list)


class ObservationEngine:
    """Detects clusters, materializes observations, and manages their lifecycle."""

    #: A cluster becomes an observation candidate when several conversations
    #: are chained together AND the chain carries at least one live dependency.
    MIN_EPISODES = 2

    def __init__(self, graph: KnowledgeGraph, summarizer=None) -> None:
        self.graph = graph
        self.summarizer = summarizer if summarizer is not None else TemplateSummarizer()
        self.observations: List[Observation] = []

    # -- read side ----------------------------------------------------------

    def active_observations(self) -> List[Observation]:
        return [o for o in self.observations if o.active]

    def get(self, uuid_: str) -> Optional[Observation]:
        return next((o for o in self.observations if o.uuid == uuid_), None)

    # -- write side (the only writer) ---------------------------------------

    def run(self, now: Optional[datetime] = None) -> RunReport:
        """Analyze the current graph and reconcile observations with it."""
        if now is None:
            episodes = self.graph.episodes_chronological()
            now = episodes[-1].timestamp if episodes else datetime.now()

        report = RunReport(clusters=detect_clusters(self.graph))
        report.candidates = [
            c for c in report.clusters
            if len(c.episode_ids) >= self.MIN_EPISODES and c.has_dependency
        ]

        detected_keys = set()
        for cluster in report.candidates:
            analysis = analyze_cluster(cluster)
            if analysis is None:
                continue
            evidence = self._evidence(cluster)
            name, summary = self.summarizer.summarize(analysis, evidence)
            key = analysis.root.name
            detected_keys.add(key)
            meta = self._meta(analysis)

            existing = next(
                (o for o in self.observations if o.active and o.key == key), None)
            if existing is None:
                obs = Observation(
                    name=name, summary=summary, key=key,
                    entities=list(evidence.entities),
                    episode_ids=[e.id for e in evidence.episodes],
                    fact_uuids=list(evidence.fact_uuids),
                    created_at=now, updated_at=now, meta=meta,
                )
                self.observations.append(obs)
                report.created.append(obs)
                continue

            new_state = (name, summary, set(e.id for e in evidence.episodes),
                         set(evidence.fact_uuids))
            old_state = (existing.name, existing.summary,
                         set(existing.episode_ids), set(existing.fact_uuids))
            if new_state == old_state:
                report.unchanged.append(existing)
                continue
            existing.name, existing.summary = name, summary
            existing.entities = list(evidence.entities)
            existing.episode_ids = [e.id for e in evidence.episodes]
            existing.fact_uuids = list(evidence.fact_uuids)
            existing.meta = meta
            existing.version += 1
            existing.updated_at = now
            report.regenerated.append(existing)

        for obs in self.observations:
            if obs.active and obs.key not in detected_keys:
                obs.status = ObservationStatus.RETIRED
                obs.retired_at = now
                report.retired.append(obs)

        return report

    # -- internals ----------------------------------------------------------

    def _evidence(self, cluster: Cluster) -> Evidence:
        episodes = [self.graph.episodes[ep_id] for ep_id in cluster.episode_ids]
        return Evidence(
            entities=list(cluster.entities),
            episodes=episodes,
            relationship_types=sorted({f.predicate.value for f in cluster.facts}),
            fact_uuids=[f.uuid for f in cluster.facts],
            fact_texts=[f.text for f in cluster.facts],
        )

    @staticmethod
    def _meta(analysis: ChainAnalysis) -> dict:
        return {
            "root": analysis.root.name,
            "root_ref": ref(analysis.root),
            "owner": analysis.owner.name if analysis.owner else None,
            "owner_ref": ref(analysis.owner) if analysis.owner else None,
            "direct": [e.name for e in analysis.direct],
            "downstream": [[n.name, via.name] for n, via in analysis.downstream],
            "cleared": [e.name for e in analysis.cleared],
            "blocked_people": {ws: p.name
                               for ws, p in analysis.blocked_people.items()},
        }
