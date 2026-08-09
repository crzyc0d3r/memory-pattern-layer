"""Demo scenario: a project-management assistant reads status updates.

Three engineers file updates over one week. Each report is accurate and
specific, each is stored and retrievable -- and none of them contains the
insight that all three blockers trace back to a single delayed task:

* Alice (Monday): the API migration is blocked, waiting on the auth service
  refactor, which the backend team owns.
* Bob (Wednesday): the payments integration is stalled, also waiting on the
  auth service refactor.
* Clara (Friday): the checkout flow cannot move forward because the payments
  integration is not ready; that work belongs to Bob. Clara never mentions the
  auth service -- her update is two hops away from the actual cause.

A follow-up from Bob later on Friday shows observation *regeneration* (new
evidence that fits an existing pattern), and the second week shows
*retirement*: the backend team ships the refactor, Alice and Bob unblock,
Clara's dependency shifts, and the pattern reforms around whatever is actually
blocking work now.
"""
from __future__ import annotations

from datetime import datetime
from typing import List

from .models import Episode

GRAPH_ID = "engineering-project"

WEEK_ONE: List[Episode] = [
    Episode(
        id="ep-01-alice",
        author="Alice",
        timestamp=datetime(2026, 7, 27, 9, 5),
        text=("The API migration is blocked. I am waiting on the auth service "
              "refactor, which is owned by the backend team."),
    ),
    Episode(
        id="ep-02-bob",
        author="Bob",
        timestamp=datetime(2026, 7, 29, 10, 12),
        text=("The payments integration is stalled. I am also waiting on the "
              "auth service refactor from the backend team."),
    ),
    Episode(
        id="ep-03-clara",
        author="Clara",
        timestamp=datetime(2026, 7, 31, 9, 40),
        text=("The checkout flow cannot move forward because the payments "
              "integration is not ready. That work belongs to Bob."),
    ),
]

WEEK_ONE_FOLLOWUP: List[Episode] = [
    Episode(
        id="ep-04-bob-followup",
        author="Bob",
        timestamp=datetime(2026, 7, 31, 17, 30),
        text=("Quick follow-up before the weekend. The payments integration "
              "remains stalled. I am waiting on the auth service refactor."),
    ),
]

WEEK_TWO: List[Episode] = [
    Episode(
        id="ep-05-dana",
        author="Dana",
        timestamp=datetime(2026, 8, 3, 9, 0),
        text=("Good news. The backend team has shipped the auth service "
              "refactor."),
    ),
    Episode(
        id="ep-06-alice",
        author="Alice",
        timestamp=datetime(2026, 8, 4, 9, 15),
        text=("The API migration is no longer blocked. We are back on "
              "schedule."),
    ),
    Episode(
        id="ep-07-bob",
        author="Bob",
        timestamp=datetime(2026, 8, 5, 11, 20),
        text=("The payments integration is back in progress. I own the "
              "remaining work."),
    ),
    Episode(
        id="ep-08-clara",
        author="Clara",
        timestamp=datetime(2026, 8, 7, 10, 5),
        text=("The checkout flow is still waiting on the payments "
              "integration. That work belongs to Bob."),
    ),
]
