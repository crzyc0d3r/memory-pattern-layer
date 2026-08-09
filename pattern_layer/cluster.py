"""Deterministic episode clustering -- the pattern *detection* stage.

The perspective flip at the heart of the layer: instead of looking at entities
connected by facts, build an **episode graph** in which conversations are the
nodes and shared fact signatures are the edges. Connected components of that
graph are clusters of conversations that talk about the same underlying
structure -- even when two episodes in the cluster share no entity at all,
because a third episode bridges them.

No embeddings, no semantic similarity, no ML model. Embedding-based clustering
groups content about similar *topics* (every engineering status update looks
alike); signature-based clustering groups episodes that reference the same
*relationships between the same entities*, which is what makes a specific
dependency chain detectable.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Tuple

from .models import DEPENDENCY_PREDICATES, Fact, Signature
from .graph import KnowledgeGraph


class _UnionFind:
    def __init__(self) -> None:
        self._parent: Dict[str, str] = {}

    def add(self, x: str) -> None:
        self._parent.setdefault(x, x)

    def find(self, x: str) -> str:
        root = x
        while self._parent[root] != root:
            root = self._parent[root]
        while self._parent[x] != root:          # path compression
            self._parent[x], x = root, self._parent[x]
        return root

    def union(self, a: str, b: str) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self._parent[rb] = ra

    def members(self) -> Dict[str, List[str]]:
        groups: Dict[str, List[str]] = {}
        for x in self._parent:
            groups.setdefault(self.find(x), []).append(x)
        return groups


@dataclass
class SharedEdge:
    """Two episodes linked by the signatures they have in common."""

    ep_a: str
    ep_b: str
    signatures: List[Signature] = field(default_factory=list)


@dataclass
class Cluster:
    """A connected component of the episode graph."""

    episode_ids: List[str] = field(default_factory=list)       # chronological
    edges: List[SharedEdge] = field(default_factory=list)
    facts: List[Fact] = field(default_factory=list)            # active, in-cluster
    entities: List[str] = field(default_factory=list)          # ranked by mentions

    @property
    def has_dependency(self) -> bool:
        return any(f.predicate in DEPENDENCY_PREDICATES for f in self.facts)

    def shared_between(self, ep_a: str, ep_b: str) -> List[Signature]:
        for edge in self.edges:
            if {edge.ep_a, edge.ep_b} == {ep_a, ep_b}:
                return edge.signatures
        return []


def detect_clusters(graph: KnowledgeGraph) -> List[Cluster]:
    """Build the episode graph over active facts and return its components.

    Episodes whose facts have all been invalidated drop out of the episode
    graph entirely -- clusters always reflect the current state of the graph.
    """
    sig_by_episode = graph.signatures_by_episode()

    # signature -> episodes that reference it (insertion-ordered)
    episodes_by_sig: Dict[Signature, List[str]] = {}
    for fact in graph.active_facts():
        eps = episodes_by_sig.setdefault(fact.signature, [])
        for ep_id in fact.episode_ids:
            if ep_id not in eps:
                eps.append(ep_id)

    uf = _UnionFind()
    for ep_id in sig_by_episode:
        uf.add(ep_id)
    for eps in episodes_by_sig.values():
        for other in eps[1:]:
            uf.union(eps[0], other)

    ts = {ep.id: (ep.timestamp, ep.id) for ep in graph.episodes.values()}
    clusters: List[Cluster] = []
    for members in uf.members().values():
        members = sorted(members, key=lambda e: ts[e])
        cluster = Cluster(episode_ids=members)
        member_set = set(members)

        # Pairwise edges from shared signatures.
        pair_sigs: Dict[Tuple[str, str], List[Signature]] = {}
        for sig, eps in episodes_by_sig.items():
            inside = [e for e in eps if e in member_set]
            for i, ep_a in enumerate(inside):
                for ep_b in inside[i + 1:]:
                    key = tuple(sorted((ep_a, ep_b)))
                    sigs = pair_sigs.setdefault(key, [])
                    if sig not in sigs:
                        sigs.append(sig)
        cluster.edges = [SharedEdge(a, b, sigs)
                         for (a, b), sigs in sorted(pair_sigs.items())]

        # Active facts whose evidence lives inside the cluster.
        cluster.facts = [f for f in graph.active_facts()
                         if member_set & set(f.episode_ids)]

        # Entities ranked by how many cluster facts mention them.
        counts: Dict[str, int] = {}
        for fact in cluster.facts:
            for name in (fact.subject.name, fact.obj.name):
                counts[name] = counts.get(name, 0) + 1
        cluster.entities = sorted(counts, key=lambda n: (-counts[n], n))

        clusters.append(cluster)

    clusters.sort(key=lambda c: ts[c.episode_ids[0]])
    return clusters
