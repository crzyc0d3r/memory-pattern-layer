"""Context assembly: what the agent actually sees, with and without the layer.

The progression of context, from raw to synthesized:

* **Episodes** store raw conversation data.
* **Facts** structure it into timestamped claims.
* **Entity summaries** narrate the history of individual nodes.
* **Observations** synthesize patterns across the cluster.

Each layer answers a different type of question; the comparison functions here
make the difference concrete: same query, same data -- one context describes
the situation, the other identifies the action.
"""
from __future__ import annotations

from typing import Dict, List, Optional

from .graph import KnowledgeGraph
from .models import Observation, Predicate, ref


def build_context_block(graph: KnowledgeGraph, query: str,
                        observations: Optional[List[Observation]] = None,
                        fact_limit: int = 6, entity_limit: int = 3) -> str:
    """Assemble the context block an agent would receive for ``query``."""
    hits = graph.search_facts(query, limit=fact_limit)
    lines: List[str] = ["# FACTS (retrieved for query: %r)" % query]
    lines += [f"- {hit.fact.text}" for hit in hits] or ["- (none)"]

    counts: Dict[str, int] = {}
    for hit in hits:
        for name in (hit.fact.subject.name, hit.fact.obj.name):
            counts[name] = counts.get(name, 0) + 1
    top_entities = sorted(counts, key=lambda n: (-counts[n], n))[:entity_limit]
    lines.append("")
    lines.append("# ENTITY SUMMARIES")
    lines += [f"- {graph.summarize_entity(name)}" for name in top_entities]

    lines.append("")
    lines.append("# OBSERVATIONS")
    if observations:
        for obs in observations:
            lines.append(f"- {obs.name}: {obs.summary}")
    else:
        lines.append("- (none available)")
    return "\n".join(lines)


def prioritization_answer(graph: KnowledgeGraph,
                          observation: Optional[Observation]) -> str:
    """Deterministic stand-in for the agent's reply to "what should we
    prioritize this week?" -- composed only from the supplied context."""
    if observation is None:
        deps = {f.subject.name: f.obj for f in graph.active_facts()
                if f.predicate is Predicate.WAITS_ON}
        lines = ["Current blockers on record:"]
        for fact in graph.active_facts():
            if fact.predicate is not Predicate.BLOCKED_ON:
                continue
            target = deps.get(fact.obj.name)
            chain = (f"; {ref(fact.obj)} is waiting on {ref(target)}"
                     if target else "")
            lines.append(f"  - {fact.text}{chain}.")
        lines.append(
            "Each item is accurate on its own. Nothing in the retrieved "
            "context says whether these blockers are related, so the "
            "ordering decision is left to you.")
        return "\n".join(lines)

    meta = observation.meta
    root_ref = meta.get("root_ref", observation.key)
    owner_ref = meta.get("owner_ref")
    header = f"Root blocker: {root_ref}"
    if owner_ref:
        header += f" (owner: {owner_ref})"
    people = []
    for ws in meta.get("direct", []) + [d[0] for d in meta.get("downstream", [])]:
        person = meta.get("blocked_people", {}).get(ws)
        if person and person not in people:
            people.append(person)
    if people:
        cleared_phrase = (", ".join(people[:-1]) + f" and {people[-1]}"
                          if len(people) > 1 else people[0])
    else:
        cleared_phrase = f"{len(meta.get('cleared', []))} downstream workstream(s)"
    action = (f"Highest-leverage action: get {owner_ref or 'the owning team'} "
              f"the resources to finish {root_ref}; that single unblock "
              f"clears {cleared_phrase}.")
    return "\n".join([header + ".", observation.summary, action])
