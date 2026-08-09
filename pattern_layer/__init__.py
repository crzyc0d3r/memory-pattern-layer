"""memory-pattern-layer: a pattern recognition layer for agent memory.

Agent memory systems store facts and retrieve the right ones at query time.
This package adds the missing piece -- pattern recognition: a deterministic,
topology-based pipeline that clusters conversations which reference the same
relationships between the same entities, then materializes each cluster as a
durable, evidence-backed *observation* an agent can act on.

Modeled on the Observations context type of the Zep memory platform
(https://help.getzep.com/observations) and the open-source Graphiti temporal
knowledge graph (https://github.com/getzep/graphiti).
"""
from .cluster import Cluster, SharedEdge, detect_clusters
from .context import build_context_block, prioritization_answer
from .extract import RuleBasedExtractor
from .graph import KnowledgeGraph
from .models import (
    Entity,
    EntityType,
    Episode,
    Fact,
    Observation,
    ObservationStatus,
    Predicate,
    Signature,
)
from .observe import ChainAnalysis, Evidence, ObservationEngine, RunReport
from .sdk import PatternLayerClient, SearchResults
from .summarize import LLMSummarizer, SummarizerUnavailable, TemplateSummarizer

__version__ = "1.0.0"

__all__ = [
    "ChainAnalysis",
    "Cluster",
    "Entity",
    "EntityType",
    "Episode",
    "Evidence",
    "Fact",
    "KnowledgeGraph",
    "LLMSummarizer",
    "Observation",
    "ObservationEngine",
    "ObservationStatus",
    "PatternLayerClient",
    "Predicate",
    "RuleBasedExtractor",
    "RunReport",
    "SearchResults",
    "SharedEdge",
    "Signature",
    "SummarizerUnavailable",
    "TemplateSummarizer",
    "build_context_block",
    "detect_clusters",
    "prioritization_answer",
    "__version__",
]
