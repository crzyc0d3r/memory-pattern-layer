"""End-to-end walkthrough of the pattern recognition layer.

Runs the project-management scenario through every stage: ingestion, the
retrieval-only baseline, signature reduction, the episode graph, observation
materialization, the with/without context comparison, SDK-style retrieval,
and finally the second week that regenerates and retires observations.
"""
from __future__ import annotations

from typing import List

from .context import build_context_block, prioritization_answer
from .extract import RuleBasedExtractor
from .graph import AppliedChanges, KnowledgeGraph
from .models import Episode, Observation
from .observe import ObservationEngine, RunReport
from .scenario import GRAPH_ID, WEEK_ONE, WEEK_ONE_FOLLOWUP, WEEK_TWO
from .sdk import PatternLayerClient

_BAR = "=" * 74
_SUB = "-" * 74


def _section(number: int, title: str) -> None:
    print(f"\n{_BAR}\n{number}. {title}\n{_BAR}")


def _ingest(graph: KnowledgeGraph, extractor: RuleBasedExtractor,
            episodes: List[Episode]) -> None:
    for ep in episodes:
        changes: AppliedChanges = graph.add_episode(ep, extractor)
        print(f"\n{ep}")
        print(f'  "{ep.text}"')
        for fact in changes.added:
            print(f"  + new fact      [{fact.uuid}] {fact.text}")
        for fact in changes.merged:
            eps = ", ".join(fact.episode_ids)
            print(f"  ~ merged into   [{fact.uuid}] {fact.text} "
                  f"(evidence now: {eps})")
        for fact in changes.invalidated:
            print(f"  x invalidated   [{fact.uuid}] {fact.text}")


def _show_observation(obs: Observation) -> None:
    print(f"\n  Name:    {obs.name}")
    print(f"  Summary: {obs.summary}")
    print(f"  Status:  {obs.status.value} (v{obs.version})   uuid: {obs.uuid}")
    print(f"  Evidence: episodes {', '.join(obs.episode_ids)}")
    print(f"            {len(obs.fact_uuids)} facts; "
          f"entities: {', '.join(obs.entities[:6])}")


def _show_run(report: RunReport) -> None:
    for obs in report.created:
        print(f"  CREATED observation (key: {obs.key})")
        _show_observation(obs)
    for obs in report.regenerated:
        print(f"  REGENERATED observation with merged evidence (key: {obs.key})")
        _show_observation(obs)
    for obs in report.retired:
        print(f"  RETIRED observation (key: {obs.key}) -- evidence no longer "
              f"supports it")
    for obs in report.unchanged:
        print(f"  unchanged: {obs.name} (v{obs.version})")


def run_demo(summarizer=None) -> None:
    graph = KnowledgeGraph(GRAPH_ID)
    extractor = RuleBasedExtractor()
    engine = ObservationEngine(graph, summarizer=summarizer)
    client = PatternLayerClient(graph, engine)

    print(_BAR)
    print("PATTERN RECOGNITION LAYER FOR AGENT MEMORY -- demo")
    print(f"graph: {GRAPH_ID} (shared project graph) | "
          f"summarizer: {engine.summarizer.mode}")
    print(_BAR)

    # ------------------------------------------------------------------ 1
    _section(1, "INGESTION -- week one: episodes become entities and facts")
    _ingest(graph, extractor, WEEK_ONE)

    # ------------------------------------------------------------------ 2
    _section(2, "RETRIEVAL BASELINE -- why better retrieval does not solve this")
    query = "what is blocking the team"
    print(f'\nQuery: "{query}"\n')
    for i, hit in enumerate(graph.search_facts(query, limit=6), start=1):
        print(f"  {i}. ({hit.score:>4}) {hit.fact.text}")
    print("\nEvery line is correct, but nothing in the result says that "
          "unblocking one\ntask clears all three people. The insight was "
          "never stored as a discrete\npiece of content; it exists in how "
          "facts connect across three conversations.")

    # ------------------------------------------------------------------ 3
    _section(3, "SIGNATURE REDUCTION -- every fact becomes an entity pair")
    for ep_id, sigs in graph.signatures_by_episode().items():
        author = graph.episodes[ep_id].author
        print(f"\n  {ep_id} ({author}):")
        print("    " + ", ".join(str(s) for s in sigs))

    # ------------------------------------------------------------------ 4
    _section(4, "EPISODE GRAPH -- conversations as nodes, shared signatures "
                "as edges")
    from .cluster import detect_clusters
    clusters = detect_clusters(graph)
    for cluster in clusters:
        print(f"\n  Connected component: {', '.join(cluster.episode_ids)}")
        for edge in cluster.edges:
            sigs = ", ".join(str(s) for s in edge.signatures)
            print(f"    {edge.ep_a} <-> {edge.ep_b}   via {sigs}")
        ids = cluster.episode_ids
        if len(ids) >= 3:
            first, last = ids[0], ids[-1]
            if not cluster.shared_between(first, last):
                print(f"    {first} and {last} share nothing directly -- they "
                      f"join the same cluster\n    because "
                      f"{', '.join(ids[1:-1])} bridges them. Pure graph "
                      f"topology: no\n    embeddings, no semantic "
                      f"similarity, no ML model.")

    # ------------------------------------------------------------------ 5
    _section(5, "OBSERVATIONS -- the cluster is summarized into durable context")
    report = engine.run()
    _show_run(report)

    print(f"\n{_SUB}\nNew evidence that fits the pattern regenerates it: Bob "
          f"files a follow-up.\n{_SUB}")
    _ingest(graph, extractor, WEEK_ONE_FOLLOWUP)
    print()
    _show_run(engine.run())

    # ------------------------------------------------------------------ 6
    _section(6, "SAME QUERY, SAME DATA -- context with and without the layer")
    ask = "What should the team prioritize this week?"
    print(f'\nPM asks: "{ask}"')

    print(f"\n{_SUB}\nWITHOUT observations (facts + entity summaries only)\n{_SUB}")
    print(build_context_block(graph, query))
    print("\nAgent answer:")
    print(prioritization_answer(graph, None))

    print(f"\n{_SUB}\nWITH observations\n{_SUB}")
    active = engine.active_observations()
    print(build_context_block(graph, query, observations=active))
    print("\nAgent answer:")
    print(prioritization_answer(graph, active[0] if active else None))

    print("\nOne response describes the situation. The other identifies "
          "the action.")

    # ------------------------------------------------------------------ 7
    _section(7, "SDK-STYLE RETRIEVAL -- list, fetch, and search observations")
    print(f'\n>>> client.graph.observation.get_by_graph_id(graph_id="{GRAPH_ID}")')
    listed = client.graph.observation.get_by_graph_id(graph_id=GRAPH_ID, limit=20)
    for obs in listed:
        print(f"    {obs.name}: {obs.summary[:64]}...")
    if listed:
        print(f'\n>>> client.graph.observation.get(uuid_="{listed[0].uuid}")')
        single = client.graph.observation.get(uuid_=listed[0].uuid)
        print(f"    v{single.version} {single.status.value}: {single.name}")
    q = "auth service dependency chain"
    print(f'\n>>> client.graph.search(graph_id="{GRAPH_ID}", query="{q}",\n'
          f'...                     scope="observations", limit=5)')
    results = client.graph.search(graph_id=GRAPH_ID, query=q,
                                  scope="observations", limit=5)
    for scored in results.observations:
        print(f"    {scored.observation.name}  score={scored.score}")

    # ------------------------------------------------------------------ 8
    _section(8, "WEEK TWO -- observations follow the evidence")
    print("\nThe backend team ships the refactor. Alice and Bob unblock, "
          "Clara's\ndependency shifts, and the pattern reforms around "
          "whatever is actually\nblocking work now.")
    _ingest(graph, extractor, WEEK_TWO)
    print()
    _show_run(engine.run())

    active = engine.active_observations()
    print(f"\n{_SUB}\nPM asks again: \"{ask}\"\n{_SUB}")
    print(prioritization_answer(graph, active[0] if active else None))

    print(f"\n{_BAR}")
    print("Layer recap -- each construct answers a different question:")
    print("  episodes   store raw conversation data")
    print("  facts      structure it into timestamped claims")
    print("  summaries  narrate the history of individual entities")
    print("  observations synthesize patterns across the cluster")
    print("Together they move an agent from recall toward understanding.")
    print(_BAR)
