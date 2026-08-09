"""End-to-end tests for the pattern recognition pipeline (stdlib unittest)."""
from __future__ import annotations

import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from pattern_layer import (  # noqa: E402
    KnowledgeGraph,
    ObservationEngine,
    PatternLayerClient,
    RuleBasedExtractor,
    Signature,
    detect_clusters,
)
from pattern_layer.scenario import (  # noqa: E402
    GRAPH_ID,
    WEEK_ONE,
    WEEK_ONE_FOLLOWUP,
    WEEK_TWO,
)


def build_week_one():
    graph = KnowledgeGraph(GRAPH_ID)
    extractor = RuleBasedExtractor()
    for episode in WEEK_ONE:
        graph.add_episode(episode, extractor)
    return graph, extractor


class TestExtractionAndSignatures(unittest.TestCase):
    def test_week_one_extracts_the_expected_facts(self):
        graph, _ = build_week_one()
        triples = {f.triple for f in graph.active_facts()}
        expected = {
            ("Alice", "BLOCKED_ON", "API Migration"),
            ("API Migration", "WAITS_ON", "Auth Service Refactor"),
            ("Auth Service Refactor", "OWNED_BY", "Backend Team"),
            ("Bob", "BLOCKED_ON", "Payments Integration"),
            ("Payments Integration", "WAITS_ON", "Auth Service Refactor"),
            ("Clara", "BLOCKED_ON", "Checkout Flow"),
            ("Checkout Flow", "WAITS_ON", "Payments Integration"),
            ("Payments Integration", "OWNED_BY", "Bob"),
        }
        self.assertEqual(triples, expected)

    def test_signature_overlaps_match_the_worked_example(self):
        graph, _ = build_week_one()
        sigs = {ep: set(s) for ep, s in graph.signatures_by_episode().items()}
        auth_backend = Signature("Auth Service Refactor", "Backend Team")
        bob_payments = Signature("Bob", "Payments Integration")
        self.assertIn(auth_backend, sigs["ep-01-alice"])
        self.assertIn(auth_backend, sigs["ep-02-bob"])
        self.assertIn(bob_payments, sigs["ep-02-bob"])
        self.assertIn(bob_payments, sigs["ep-03-clara"])
        # Episode 1 and episode 3 share nothing directly.
        self.assertEqual(sigs["ep-01-alice"] & sigs["ep-03-clara"], set())


class TestClusteringAndObservations(unittest.TestCase):
    def test_bridge_puts_all_three_episodes_in_one_component(self):
        graph, _ = build_week_one()
        clusters = detect_clusters(graph)
        self.assertEqual(len(clusters), 1)
        self.assertEqual(clusters[0].episode_ids,
                         ["ep-01-alice", "ep-02-bob", "ep-03-clara"])

    def test_observation_names_the_root_blocker(self):
        graph, _ = build_week_one()
        engine = ObservationEngine(graph)
        report = engine.run()
        self.assertEqual(len(report.created), 1)
        obs = report.created[0]
        self.assertEqual(obs.key, "Auth Service Refactor")
        self.assertEqual(obs.meta["owner"], "Backend Team")
        self.assertEqual(obs.meta["cleared"],
                         ["API Migration", "Payments Integration",
                          "Checkout Flow"])
        self.assertEqual(len(obs.episode_ids), 3)
        self.assertIn("root blocker", obs.summary)

    def test_new_fitting_evidence_regenerates_the_observation(self):
        graph, extractor = build_week_one()
        engine = ObservationEngine(graph)
        engine.run()
        for episode in WEEK_ONE_FOLLOWUP:
            graph.add_episode(episode, extractor)
        report = engine.run()
        self.assertEqual(len(report.regenerated), 1)
        obs = report.regenerated[0]
        self.assertEqual(obs.version, 2)
        self.assertIn("ep-04-bob-followup", obs.episode_ids)

    def test_week_two_retires_the_old_pattern_and_forms_a_new_one(self):
        graph, extractor = build_week_one()
        engine = ObservationEngine(graph)
        engine.run()
        for episode in WEEK_ONE_FOLLOWUP + WEEK_TWO:
            graph.add_episode(episode, extractor)
        report = engine.run()
        self.assertEqual([o.key for o in report.retired],
                         ["Auth Service Refactor"])
        self.assertEqual([o.key for o in report.created],
                         ["Payments Integration"])
        new_obs = report.created[0]
        self.assertEqual(new_obs.meta["owner"], "Bob")
        self.assertEqual(new_obs.meta["blocked_people"],
                         {"Checkout Flow": "Clara"})


class TestRetrievalSurfaces(unittest.TestCase):
    def test_baseline_search_returns_accurate_but_structureless_facts(self):
        graph, _ = build_week_one()
        hits = graph.search_facts("what is blocking the team", limit=6)
        texts = [h.fact.text for h in hits]
        self.assertEqual(len(texts), 6)
        self.assertIn("Alice is blocked on the API migration", texts)
        self.assertIn("The checkout flow is waiting on the payments integration",
                      texts)

    def test_sdk_facade_lists_fetches_and_searches_observations(self):
        graph, _ = build_week_one()
        engine = ObservationEngine(graph)
        engine.run()
        client = PatternLayerClient(graph, engine)
        listed = client.graph.observation.get_by_graph_id(graph_id=GRAPH_ID)
        self.assertEqual(len(listed), 1)
        fetched = client.graph.observation.get(uuid_=listed[0].uuid)
        self.assertIs(fetched, listed[0])
        results = client.graph.search(graph_id=GRAPH_ID,
                                      query="auth service dependency chain",
                                      scope="observations", limit=5)
        self.assertEqual(len(results.observations), 1)
        self.assertGreater(results.observations[0].score, 0.5)
        self.assertEqual(client.graph.observation.get_by_graph_id(
            graph_id="some-other-graph"), [])


if __name__ == "__main__":
    unittest.main(verbosity=2)
