from io import BytesIO

import pytest
from fastapi.testclient import TestClient
from pypdf import PdfReader

from link_sieve.api import app


@pytest.mark.parametrize(
    "params",
    [
        {"matched": True, "target": 75, "ranker": "logreg", "threshold": 0, "daily_slots": 100},
        {"matched": True, "target": 100, "threshold": 1},
        {"matched": True, "scheme": "http"},
    ],
)
def test_report_and_error_inspection(params):
    with TestClient(app) as client:
        plan = client.get("/api/plan", params=params).json()
        r = client.get("/api/report.pdf", params=params)
        assert r.status_code == 200
        summary = plan["scenario"]
        run = summary["run"]
        assert run["run_id"] == r.headers["x-run-id"]
        pages = PdfReader(BytesIO(r.content)).pages
        assert len(pages) == 1
        text = pages[0].extract_text()
        for field in ("run_id", "start_date", "end_date", "evidence_version"):
            assert run[field] in text
        assert f"{run['cohort_rows']:,} links" in text
        assert f"{plan['target_percent']}% capture" in text
        for outcome in ("tp", "fp", "fn", "tn"):
            resp = client.get("/api/scenario/queue", params={**params, "outcome": outcome})
            assert resp.status_code == 200
            data = resp.json()
            assert data["total_matching"] == summary["models"][run["ranker"]][outcome]
            assert all(row["outcome"] == outcome for row in data["rows"])
            assert data["run"] == run
