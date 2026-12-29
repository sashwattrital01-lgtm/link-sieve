"""Independent checks for the inverse planner and the evidence audit."""

from itertools import product

import numpy as np
import pytest
from fastapi.testclient import TestClient
from sklearn.metrics import average_precision_score

from link_sieve.api import app
from link_sieve.engine import ScenarioRequest
from link_sieve.planner import solve_goal


def test_goals_match_exhaustive_capacity_search():
    scores = np.array([0.95, 0.90, 0.90, 0.90, 0.80, 0.20])
    for truth in product([0, 1], repeat=len(scores)):
        y = np.array(truth)
        for floor in (0, 0.9, 0.900001, 1):
            req = ScenarioRequest(
                start_date="2028-02-28", end_date="2028-02-29", threshold=floor, daily_slots=1
            )
            for target in (1, 50, 66, 67, 90, 100):
                goal = solve_goal(scores, y, req, target)
                valid = [
                    d
                    for d in range(1, 4)
                    if 100 * sum(y[scores >= floor][: d * 2]) >= target * sum(y)
                ]
                if not sum(y):
                    assert goal.status == "no_positives"
                elif not valid:
                    assert goal.status == "floor" and goal.floor_limit < floor
                else:
                    assert goal.status == "reachable"
                    assert goal.daily_slots == min(valid)
                    assert goal.worst_order_slots >= min(valid)
                    ordered = np.array([y[0], *sorted(y[1:4]), *y[4:]])
                    assert goal.worst_order_slots == next(
                        d
                        for d in range(1, 4)
                        if 100 * sum(ordered[scores >= floor][: d * 2]) >= target * sum(y)
                    )


@pytest.mark.parametrize("model", ["hist_gbdt", "logreg"])
def test_matched_cohort_and_goal_action(model):
    with TestClient(app) as client:
        params = {"ranker": model, "matched": True, "threshold": 0, "target": 90}
        response = client.get("/api/plan", params=params)
        assert response.status_code == 200
        plan = response.json()
        audit = client.get("/api/models").json()["matched"]
        assert audit["rows"] == plan["scenario"]["run"]["cohort_rows"]
        assert audit["positives"] == plan["scenario"]["run"]["cohort_phishing"]
        assert audit["valid_draws"] >= 390
        frame = app.state.bundle.frame
        subset = frame[frame.matched.astype(bool)]
        ap = average_precision_score(subset.is_phishing, subset["score_" + model])
        assert audit["estimates"][model]["value"] == pytest.approx(ap, abs=1e-8)
        goal = plan["goals"][model]
        params.pop("target")
        for daily, expected in [(goal["daily_slots"], True), (goal["daily_slots"] - 1, False)]:
            if daily <= 0:
                continue
            query = client.get("/api/scenario", params={**params, "daily_slots": daily}).json()
            assert (query["models"][model]["tp"] >= goal["required_hits"]) is expected
        assert client.get("/api/plan", params={"target": 101}).status_code == 422
        assert client.get("/api/plan", params={"end_date": "2000-01-01"}).status_code == 422
