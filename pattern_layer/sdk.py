"""A small in-process client facade for retrieving observations.

The surface mirrors the retrieval API of Zep's hosted SDK
(https://help.getzep.com/observations) so the demo reads like production code:

    client = PatternLayerClient(graph, engine)

    # List the observations materialized for a graph.
    observations = client.graph.observation.get_by_graph_id(
        graph_id="engineering-project", limit=20)

    # Fetch a single observation by UUID.
    single = client.graph.observation.get(uuid_=observations[0].uuid)

    # Search a graph specifically for observations.
    results = client.graph.search(graph_id="engineering-project",
                                  query="root blocker", scope="observations")

Everything is served from the local :class:`KnowledgeGraph` and
:class:`ObservationEngine`; no network calls are made.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional

from .graph import KnowledgeGraph, ScoredFact, tokenize
from .models import Observation
from .observe import ObservationEngine


@dataclass
class ScoredObservation:
    observation: Observation
    score: float


@dataclass
class SearchResults:
    observations: List[ScoredObservation] = field(default_factory=list)
    edges: List[ScoredFact] = field(default_factory=list)


class _ObservationAPI:
    def __init__(self, graph: KnowledgeGraph, engine: ObservationEngine) -> None:
        self._graph = graph
        self._engine = engine

    def get_by_graph_id(self, graph_id: str, limit: int = 20,
                        include_retired: bool = False) -> List[Observation]:
        if graph_id != self._graph.graph_id:
            return []
        observations = (self._engine.observations if include_retired
                        else self._engine.active_observations())
        return observations[:limit]

    def get(self, uuid_: str) -> Optional[Observation]:
        return self._engine.get(uuid_)


class _GraphAPI:
    def __init__(self, graph: KnowledgeGraph, engine: ObservationEngine) -> None:
        self._graph = graph
        self.observation = _ObservationAPI(graph, engine)

    def search(self, graph_id: str, query: str, scope: str = "edges",
               limit: int = 10) -> SearchResults:
        if graph_id != self._graph.graph_id:
            return SearchResults()
        if scope == "observations":
            q_tokens = tokenize(query)
            scored: List[ScoredObservation] = []
            for obs in self.observation._engine.active_observations():
                doc_tokens = tokenize(f"{obs.name} {obs.summary}")
                if not q_tokens:
                    continue
                score = round(len(q_tokens & doc_tokens) / len(q_tokens), 2)
                if score > 0:
                    scored.append(ScoredObservation(obs, score))
            scored.sort(key=lambda s: -s.score)
            return SearchResults(observations=scored[:limit])
        return SearchResults(edges=self._graph.search_facts(query, limit=limit))


class PatternLayerClient:
    """Entry point: ``client.graph.observation.*`` and ``client.graph.search``."""

    def __init__(self, graph: KnowledgeGraph, engine: ObservationEngine) -> None:
        self.graph = _GraphAPI(graph, engine)
