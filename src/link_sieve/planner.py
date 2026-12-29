"""Inverse capacity planning on a frozen ranking, including uncertainty at tied scores."""

from __future__ import annotations

from typing import Literal

import numpy as np
from pydantic import BaseModel

from link_sieve.config import MODEL_IDS
from link_sieve.engine import (
    RankerId,
    ScenarioRequest,
    ScenarioSummaryResponse,
    build_filter_indices,
    evaluate_scenario,
    rank_subset,
)
from link_sieve.evidence import EvidenceBundle


class Goal(BaseModel):
    status: Literal["reachable", "floor", "no_positives"]
    required_hits: int
    eligible_hits: int
    minimum_reviews: int | None = None
    daily_slots: int | None = None
    worst_order_slots: int | None = None
    floor_limit: float | None = None
    tied_rows: int = 0
    next_reviews: int
    next_hits: int


class Plan(BaseModel):
    scenario: ScenarioSummaryResponse
    target_percent: int
    plan_id: str
    goals: dict[RankerId, Goal]


def solve_goal(
    scores: np.ndarray, labels: np.ndarray, request: ScenarioRequest, target: int
) -> Goal:
    """Scores descend, then opaque IDs ascend. Labels are read only after order is fixed."""
    if not 1 <= target <= 100:
        raise ValueError("Capture goal must be between 1 and 100 percent.")
    hits = np.flatnonzero(labels)
    needed = (len(hits) * target + 99) // 100
    eligible = int(np.count_nonzero(scores >= request.threshold))
    n_eligible_hits = int(np.searchsorted(hits, eligible))
    start = min(eligible, request.budget)
    end = min(eligible, start + 100)
    common = {
        "required_hits": needed,
        "eligible_hits": n_eligible_hits,
        "next_reviews": end - start,
        "next_hits": int(labels[start:end].sum()),
    }
    if not needed:
        return Goal(status="no_positives", **common)
    # The score at the required hit is the largest feasible inclusive floor.
    pos = int(hits[needed - 1])
    score = float(scores[pos])
    if needed > n_eligible_hits:
        return Goal(status="floor", floor_limit=score, **common)
    # Maximize the required rank over all permutations inside this tied block.
    # A block remains eligible as a whole because the score cutoff is inclusive.
    tied = np.flatnonzero(scores == score)
    left, right = int(tied[0]), int(tied[-1]) + 1
    remaining = needed - int(labels[:left].sum())
    worst = right - int(labels[left:right].sum()) + remaining
    days = request.inclusive_days
    return Goal(
        status="reachable",
        minimum_reviews=pos + 1,
        daily_slots=(pos + days) // days,
        worst_order_slots=(worst + days - 1) // days,
        floor_limit=score,
        tied_rows=len(tied),
        **common,
    )


def evaluate_plan(bundle: EvidenceBundle, request: ScenarioRequest, target: int) -> Plan:
    indices = build_filter_indices(bundle, request.filters)
    summary = evaluate_scenario(bundle, request)
    goals = {}
    for model in MODEL_IDS:
        _, scores, truth = rank_subset(bundle, indices, model)
        goals[model] = solve_goal(scores, truth, request, target)
    return Plan(
        scenario=summary,
        target_percent=target,
        plan_id=f"{summary.run.run_id}-g{target}",
        goals=goals,
    )
