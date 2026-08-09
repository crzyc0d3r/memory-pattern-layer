"""Summarizers: turn a detected cluster's structure into a name + summary.

Every structural property of an observation -- which entities, which
conversations, the dependency chain, the time window -- is decided by the
deterministic pipeline in :mod:`pattern_layer.cluster` and
:mod:`pattern_layer.observe`. The summarizer's only job is to render that
structure as readable prose, steered toward durable signals (decisions,
constraints, dependencies, state changes) and restricted to what the evidence
explicitly supports.

Two implementations:

* :class:`TemplateSummarizer` -- fully offline and deterministic (default).
* :class:`LLMSummarizer` -- a single constrained chat-completion call per
  cluster against any OpenAI-compatible API. Needs only the ``OPENAI_API_KEY``
  environment variable (plus optional ``OPENAI_MODEL`` / ``OPENAI_BASE_URL``);
  the model receives the cluster's key entities, the supporting conversations
  in chronological order, and the relationship types -- it never decides what
  gets grouped.
"""
from __future__ import annotations

import json
import os
import urllib.request
from typing import TYPE_CHECKING, Tuple

from .models import number_word, ref, sentence_case

if TYPE_CHECKING:  # pragma: no cover - typing only
    from .observe import ChainAnalysis, Evidence


class SummarizerUnavailable(RuntimeError):
    """Raised when a live LLM summarizer cannot run (e.g. no API key)."""


class TemplateSummarizer:
    """Deterministic offline renderer for dependency-chain clusters."""

    mode = "offline-template"

    def summarize(self, analysis: "ChainAnalysis",
                  evidence: "Evidence") -> Tuple[str, str]:
        root, owner = analysis.root, analysis.owner
        cleared = analysis.cleared
        n = len(cleared)

        if n >= 2:
            name = f"{sentence_case(root.name)} blocking multiple workstreams"
        elif n == 1:
            name = f"{sentence_case(root.name)} blocking {ref(cleared[0])}"
        else:
            name = f"{sentence_case(root.name)} dependency pattern"

        sentences = []
        owner_clause = f", owned by {ref(owner)}," if owner else ""
        plural = "s" if n != 1 else ""
        sentences.append(
            f"The {_low(root.name)}{owner_clause} is the root blocker in a "
            f"dependency chain affecting {number_word(n)} workstream{plural}.")

        direct_phrases = [self._phrase(e, analysis) for e in analysis.direct]
        if len(direct_phrases) == 1:
            sentences.append(f"{_cap(direct_phrases[0])} is waiting on it directly.")
        elif len(direct_phrases) == 2:
            sentences.append(
                f"{_cap(direct_phrases[0])} and {direct_phrases[1]} are both "
                f"waiting on it directly.")
        elif direct_phrases:
            listing = ", ".join(direct_phrases[:-1]) + f", and {direct_phrases[-1]}"
            sentences.append(f"{_cap(listing)} are all waiting on it directly.")

        for node, via in analysis.downstream:
            sentences.append(
                f"{_cap(self._phrase(node, analysis))} is blocked downstream "
                f"of the {_low(via.name)}.")

        if n >= 3:
            sentences.append(
                f"Unblocking the {_low(root.name)} clears all {number_word(n)}.")
        elif n == 2:
            sentences.append(f"Unblocking the {_low(root.name)} clears both.")
        elif n == 1:
            sentences.append(
                f"Unblocking the {_low(root.name)} clears the remaining "
                f"downstream work.")

        return name, " ".join(sentences)

    @staticmethod
    def _phrase(entity, analysis: "ChainAnalysis") -> str:
        person = analysis.blocked_people.get(entity.name)
        if person is not None:
            return f"{person.name}'s {_low(entity.name)}"
        return f"the {_low(entity.name)}"


class LLMSummarizer:
    """Single constrained LLM call per cluster (OpenAI-compatible API)."""

    mode = "live-llm"

    _SYSTEM = (
        "You write observations for an agent memory system. An observation is "
        "a durable, evidence-backed pattern detected across several "
        "conversations. Use ONLY the evidence provided; do not invent facts. "
        "Prefer durable signals: decisions, constraints, dependencies, and "
        "state changes. Respond with a JSON object with exactly two keys: "
        "'name' (a short headline) and 'summary' (3-5 sentences describing "
        "the dependency structure and what unblocking the root would clear)."
    )

    def __init__(self, api_key: str, model: str = "gpt-4o-mini",
                 base_url: str = "https://api.openai.com/v1",
                 timeout: float = 60.0) -> None:
        self.api_key = api_key
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout

    @classmethod
    def from_env(cls) -> "LLMSummarizer":
        api_key = os.environ.get("OPENAI_API_KEY", "").strip()
        if not api_key:
            raise SummarizerUnavailable(
                "OPENAI_API_KEY is not set. Run without --live to use the "
                "offline template summarizer.")
        return cls(
            api_key=api_key,
            model=os.environ.get("OPENAI_MODEL", "gpt-4o-mini"),
            base_url=os.environ.get("OPENAI_BASE_URL",
                                    "https://api.openai.com/v1"),
        )

    def summarize(self, analysis: "ChainAnalysis",
                  evidence: "Evidence") -> Tuple[str, str]:
        payload = {
            "model": self.model,
            "temperature": 0,
            "response_format": {"type": "json_object"},
            "messages": [
                {"role": "system", "content": self._SYSTEM},
                {"role": "user", "content": self._render_evidence(analysis, evidence)},
            ],
        }
        request = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
            },
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as resp:
                data = json.load(resp)
            content = data["choices"][0]["message"]["content"]
            parsed = json.loads(content)
            return str(parsed["name"]).strip(), str(parsed["summary"]).strip()
        except Exception as exc:  # noqa: BLE001 - surface a single clear error
            raise SummarizerUnavailable(f"LLM summarizer failed: {exc}") from exc

    @staticmethod
    def _render_evidence(analysis: "ChainAnalysis", evidence: "Evidence") -> str:
        lines = ["Structural analysis (computed deterministically):"]
        lines.append(f"- Root of the dependency chain: {analysis.root.name}")
        if analysis.owner:
            lines.append(f"- Root owner: {analysis.owner.name}")
        lines.append(
            "- Directly waiting: " + ", ".join(e.name for e in analysis.direct))
        for node, via in analysis.downstream:
            lines.append(f"- Downstream: {node.name} (via {via.name})")
        lines.append(
            "- Relationship types: " + ", ".join(evidence.relationship_types))
        lines.append("- Key entities: " + ", ".join(evidence.entities))
        lines.append("")
        lines.append("Supporting conversations (chronological):")
        for ep in evidence.episodes:
            lines.append(f"- {ep.timestamp:%Y-%m-%d} {ep.author}: {ep.text}")
        lines.append("")
        lines.append("Extracted facts serving as evidence:")
        for text in evidence.fact_texts:
            lines.append(f"- {text}")
        return "\n".join(lines)


def _low(name: str) -> str:
    from .models import smart_lower
    return smart_lower(name)


def _cap(text: str) -> str:
    from .models import cap_first
    return cap_first(text)
