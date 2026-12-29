"""Tests for scenario engine invariants, FastAPI contract, and CSV export identity."""

from __future__ import annotations

import csv
import io
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

from link_sieve.api import create_app
from link_sieve.engine import (
    ScenarioFilters,
    ScenarioRequest,
    compute_run_id,
    evaluate_scenario,
    rank_subset,
)
from link_sieve.evidence import EvidenceBundle


def _synthetic_bundle(truth_values: list[int], scores_gbdt: list[float], scores_lr: list[float]) -> EvidenceBundle:
    n = len(truth_values)
    row_ids = [f"ls_{i:016x}" for i in range(n)]
    frame = pd.DataFrame(
        {
            "row_id": row_ids,
            "score_hist_gbdt": scores_gbdt,
            "score_logreg": scores_lr,
            "is_phishing": truth_values,
            "scheme": ["https"] * n,
            "host_kind": ["domain"] * n,
            "length_band": ["short"] * n,
            "subdomain_band": ["none"] * n,
            "path_depth_band": ["root"] * n,
            "has_query": [False] * n,
            "has_digits_in_host": [False] * n,
            "has_encoded_chars": [False] * n,
            "has_at_symbol": [False] * n,
            "host_is_ip": [False] * n,
            "url_length": [25] * n,
            "subdomain_count": [0] * n,
            "path_depth": [0] * n,
            "digit_ratio": [0.0] * n,
        }
    )
    row_id_arr = frame["row_id"].to_numpy(dtype=str)
    order = np.argsort(row_id_arr, kind="mergesort")
    row_id_rank = np.empty(n, dtype=np.int32)
    row_id_rank[order] = np.arange(n, dtype=np.int32)
    return EvidenceBundle(
        artifacts_dir=Path("."),
        manifest={"evidence_version": "ev_synth0000001"},
        eda={},
        split_audit={},
        metrics={},
        frame=frame,
        row_id_array=row_id_arr,
        row_id_rank=row_id_rank,
        truth=np.array(truth_values, dtype=np.int8),
        scores={
            "hist_gbdt": np.array(scores_gbdt, dtype=np.float64),
            "logreg": np.array(scores_lr, dtype=np.float64),
        },
        filter_facets={},
    )


def test_ranking_is_deterministic_tie_broken_and_label_independent() -> None:
    scores = [0.80, 0.90, 0.80, 0.40, 0.80]
    b1 = _synthetic_bundle([1, 0, 1, 0, 0], scores, [0.5] * 5)
    b2 = _synthetic_bundle([0, 1, 0, 1, 1], scores, [0.5] * 5)

    idx = np.arange(5)
    r1_idx, r1_scores, _ = rank_subset(b1, idx, "hist_gbdt")
    r2_idx, r2_scores, _ = rank_subset(b2, idx, "hist_gbdt")

    # Flipping ALL truth labels produces identical ordering.
    assert r1_idx.tolist() == r2_idx.tolist()
    assert r1_scores.tolist() == r2_scores.tolist()
    # Ties at 0.80 break deterministically by row_id ascending: 0, 2, 4.
    assert r1_idx.tolist() == [1, 0, 2, 4, 3]


def test_capacity_threshold_and_explicit_undefined_rates() -> None:
    bundle = _synthetic_bundle(
        truth_values=[1, 0, 1, 1, 0],
        scores_gbdt=[0.95, 0.85, 0.75, 0.40, 0.10],
        scores_lr=[0.60, 0.70, 0.55, 0.50, 0.20],
    )
    # 2 inclusive days * 1 slot = budget 2; 3 rows eligible >= 0.5 -> capacity binds.
    req = ScenarioRequest(
        start_date=date(2026, 1, 5),
        end_date=date(2026, 1, 6),
        daily_slots=1,
        threshold=0.5,
        ranker="hist_gbdt",
    )
    res = evaluate_scenario(bundle, req)
    assert res.run.inclusive_days == 2
    assert res.run.budget == 2
    m = res.models["hist_gbdt"]
    assert m.eligible_count == 3
    assert m.selected_count == 2
    assert m.tp == 1 and m.fp == 1 and m.fn == 2 and m.tn == 1
    assert m.unselected_breakdown.deferred_capacity_total == 1
    assert m.unselected_breakdown.deferred_capacity_phishing == 1
    assert m.unselected_breakdown.below_threshold_total == 2
    assert m.precision.numerator == 1 and m.precision.denominator == 2 and m.precision.defined is True
    assert m.recall.numerator == 1 and m.recall.denominator == 3 and m.recall.defined is True
    assert m.binding_constraint == "capacity"

    # Threshold 0.99 leaves zero eligible -> precision undefined (value=None, defined=False).
    req_high = req.model_copy(update={"threshold": 0.99})
    high = evaluate_scenario(bundle, req_high).models["hist_gbdt"]
    assert high.selected_count == 0
    assert high.precision.value is None and high.precision.defined is False
    assert high.recall.value == 0.0 and high.recall.defined is True


def test_run_id_normalization_and_sensitivity() -> None:
    r1 = ScenarioRequest(filters=ScenarioFilters(scheme=["https", "http", "https"]))
    r2 = ScenarioRequest(filters=ScenarioFilters(scheme=["http", "https"]))
    r3 = ScenarioRequest(daily_slots=501)
    assert compute_run_id("ev_a", r1) == compute_run_id("ev_a", r2)
    assert compute_run_id("ev_a", r1) != compute_run_id("ev_a", r3)
    assert compute_run_id("ev_a", r1) != compute_run_id("ev_b", r1)


def test_api_endpoints_and_csv_export_identity() -> None:
    with TestClient(create_app()) as client:
        health = client.get("/health")
        assert health.status_code == 200
        h_body = health.json()
        assert h_body["integrity_ok"] is True
        assert h_body["runtime_network_requests"] is False

        meta = client.get("/api/meta")
        assert meta.status_code == 200
        assert meta.json()["evidence_version"] == h_body["evidence_version"]

        assert client.get("/api/eda").status_code == 200
        assert client.get("/api/splits").status_code == 200
        assert client.get("/api/models").status_code == 200

        # POST and GET return identical run_id and confusion counts.
        payload = {
            "start_date": "2026-01-05",
            "end_date": "2026-01-08",
            "daily_slots": 400,
            "threshold": 0.45,
            "ranker": "hist_gbdt",
            "filters": {"scheme": ["https"], "length_band": ["short", "medium", "long"]},
        }
        post_res = client.post("/api/scenario", json=payload)
        assert post_res.status_code == 200
        summary = post_res.json()

        params = {
            "start_date": "2026-01-05",
            "end_date": "2026-01-08",
            "daily_slots": 400,
            "threshold": 0.45,
            "ranker": "hist_gbdt",
            "scheme": ["https"],
            "length_band": ["long", "short", "medium"],
        }
        get_res = client.get("/api/scenario", params=params)
        assert get_res.status_code == 200
        assert get_res.json()["run"]["run_id"] == summary["run"]["run_id"]
        assert get_res.json()["models"] == summary["models"]

        gbdt_m = summary["models"]["hist_gbdt"]
        lr_m = summary["models"]["logreg"]
        # Identical filtered cohort and budget across both models.
        assert gbdt_m["cohort_rows"] == lr_m["cohort_rows"] == summary["run"]["cohort_rows"]
        assert gbdt_m["budget"] == lr_m["budget"] == 1600
        assert gbdt_m["tp"] + gbdt_m["fp"] == gbdt_m["selected_count"]
        assert gbdt_m["fn"] + gbdt_m["tn"] == gbdt_m["unselected_count"]

        # Capture curve is ROC-free and matches cohort size.
        curve_res = client.get("/api/scenario/curve", params=params)
        assert curve_res.status_code == 200
        curve = curve_res.json()
        assert curve["curve_type"] == "capture_at_capacity_roc_free"
        assert curve["run"]["run_id"] == summary["run"]["run_id"]
        last_pt = curve["models"]["hist_gbdt"][-1]
        assert last_pt["rank_k"] == summary["run"]["cohort_rows"]
        assert last_pt["phishing_captured"] == summary["run"]["cohort_phishing"]

        # Score distribution bins sum exactly to cohort_rows.
        dist_res = client.get("/api/scenario/distribution", params=params)
        assert dist_res.status_code == 200
        dist = dist_res.json()
        for m_id in ("hist_gbdt", "logreg"):
            assert sum(b["total_count"] for b in dist["models"][m_id]) == summary["run"]["cohort_rows"]

        # Queue page matches top of CSV export identically.
        q_res = client.get("/api/scenario/queue", params={**params, "offset": 0, "limit": 25})
        assert q_res.status_code == 200
        queue = q_res.json()
        assert queue["total_matching"] == summary["run"]["cohort_rows"]
        assert len(queue["rows"]) == 25

        csv_res = client.get("/api/scenario/export.csv", params=params)
        assert csv_res.status_code == 200
        assert csv_res.headers["X-Run-Id"] == summary["run"]["run_id"]
        parsed = list(csv.DictReader(io.StringIO(csv_res.text)))
        assert len(parsed) == summary["run"]["cohort_rows"]

        # First 25 rows match queue order, row_id, score, decision, and outcome identically.
        for q_row, c_row in zip(queue["rows"], parsed[:25]):
            assert c_row["row_id"] == q_row["row_id"]
            assert int(c_row["rank"]) == q_row["rank"]
            assert c_row["decision"] == q_row["decision"]
            assert c_row["outcome"] == q_row["outcome"]
            assert abs(float(c_row["score"]) - q_row["score"]) <= 1e-6

        # Export confusion totals reconcile 100% with summary.
        assert sum(1 for r in parsed if r["outcome"] == "tp") == gbdt_m["tp"]
        assert sum(1 for r in parsed if r["outcome"] == "fp") == gbdt_m["fp"]
        assert sum(1 for r in parsed if r["outcome"] == "fn") == gbdt_m["fn"]
        assert sum(1 for r in parsed if r["outcome"] == "tn") == gbdt_m["tn"]


def test_api_empty_cohort_and_invalid_inputs() -> None:
    with TestClient(create_app()) as client:
        empty_params = {"scheme": ["other"], "host_kind": ["ip"]}
        res = client.get("/api/scenario", params=empty_params)
        assert res.status_code == 200
        body = res.json()
        assert body["run"]["cohort_rows"] == 0
        m = body["models"]["hist_gbdt"]
        assert m["precision"]["defined"] is False and m["precision"]["value"] is None
        assert m["recall"]["defined"] is False and m["recall"]["value"] is None
        assert m["binding_constraint"] == "empty_cohort"

        csv_res = client.get("/api/scenario/export.csv", params=empty_params)
        assert csv_res.status_code == 200
        assert len(list(csv.DictReader(io.StringIO(csv_res.text)))) == 0

        # Invalid inputs must return 422.
        assert client.get("/api/scenario", params={"start_date": "2026-02-01", "end_date": "2026-01-01"}).status_code == 422
        assert client.get("/api/scenario", params={"daily_slots": 0}).status_code == 422
        assert client.get("/api/scenario", params={"threshold": 1.5}).status_code == 422
        assert client.get("/api/scenario", params={"ranker": "random_forest"}).status_code == 422
        assert client.get("/api/scenario", params={"scheme": ["ftp"]}).status_code == 422
        assert client.post("/api/scenario", json={"unexpected_field": 123}).status_code == 422
