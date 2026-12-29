"""Typed FastAPI service exposing LinkSieve offline review-capacity analytics."""

from __future__ import annotations

from contextlib import asynccontextmanager
from datetime import date
from pathlib import Path
from typing import Any

from fastapi import Depends, FastAPI, HTTPException, Query, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ValidationError

from link_sieve import __version__
from link_sieve.brief import render_brief
from link_sieve.config import (
    DEFAULT_ARTIFACTS_DIR,
    DEFAULT_DAILY_SLOTS,
    DEFAULT_END_DATE,
    DEFAULT_QUEUE_LIMIT,
    DEFAULT_RANKER,
    DEFAULT_START_DATE,
    DEFAULT_THRESHOLD,
    FILTER_OPTIONS,
    LIMITATIONS,
    MAX_DAILY_SLOTS,
    MAX_QUEUE_LIMIT,
    MODEL_IDS,
    MODEL_LABELS,
)
from link_sieve.engine import (
    CaptureCurveResponse,
    DecisionFilter,
    OutcomeKind,
    QueueResponse,
    RankerId,
    ScenarioFilters,
    ScenarioRequest,
    ScenarioSummaryResponse,
    ScoreDistributionResponse,
    evaluate_capture_curve,
    evaluate_queue,
    evaluate_scenario,
    evaluate_score_distribution,
    iter_queue_csv,
)
from link_sieve.evidence import EvidenceBundle, EvidenceIntegrityError, load_evidence_bundle
from link_sieve.planner import Plan, evaluate_plan


class HealthResponse(BaseModel):
    status: str
    service: str
    version: str
    evidence_version: str
    integrity_ok: bool
    test_rows: int
    phishing_rows: int
    legitimate_rows: int
    models_loaded: list[str]
    runtime_network_requests: bool = False


class MetaResponse(BaseModel):
    service: str
    version: str
    evidence_version: str
    source: dict[str, Any]
    label_mapping: dict[str, Any]
    models: list[dict[str, str]]
    features: dict[str, Any]
    filter_options: dict[str, list[str]]
    filter_facets: dict[str, list[dict[str, Any]]]
    default_scenario: dict[str, Any]
    limitations: list[str]
    split_summary: dict[str, Any]
    artifact_hashes: dict[str, str]


def _parse_query_scenario(
    start_date: date = Query(default=date.fromisoformat(DEFAULT_START_DATE)),
    end_date: date = Query(default=date.fromisoformat(DEFAULT_END_DATE)),
    daily_slots: int = Query(default=DEFAULT_DAILY_SLOTS, ge=1, le=MAX_DAILY_SLOTS),
    threshold: float = Query(default=DEFAULT_THRESHOLD, ge=0.0, le=1.0),
    ranker: RankerId = Query(default=DEFAULT_RANKER),
    matched: bool = Query(default=False),
    scheme: list[str] = Query(default_factory=list),
    host_kind: list[str] = Query(default_factory=list),
    length_band: list[str] = Query(default_factory=list),
    subdomain_band: list[str] = Query(default_factory=list),
    path_depth_band: list[str] = Query(default_factory=list),
    has_query: bool | None = Query(default=None),
    has_digits_in_host: bool | None = Query(default=None),
) -> ScenarioRequest:
    try:
        filters = ScenarioFilters(
            matched=matched,
            scheme=scheme,  # type: ignore[arg-type]
            host_kind=host_kind,  # type: ignore[arg-type]
            length_band=length_band,  # type: ignore[arg-type]
            subdomain_band=subdomain_band,  # type: ignore[arg-type]
            path_depth_band=path_depth_band,  # type: ignore[arg-type]
            has_query=has_query,
            has_digits_in_host=has_digits_in_host,
        )
        return ScenarioRequest(
            start_date=start_date,
            end_date=end_date,
            daily_slots=daily_slots,
            threshold=threshold,
            ranker=ranker,
            filters=filters,
        )
    except ValidationError as exc:
        safe_errors = [
            {
                "loc": [str(part) for part in err["loc"]],
                "msg": err["msg"],
                "type": err["type"],
            }
            for err in exc.errors(include_url=False)
        ]
        raise HTTPException(status_code=422, detail=safe_errors) from exc


def create_app(artifacts_dir: Path | None = None) -> FastAPI:
    """Create the LinkSieve FastAPI application backed by verified offline artifacts."""
    resolved_dir = Path(artifacts_dir or DEFAULT_ARTIFACTS_DIR)

    @asynccontextmanager
    async def lifespan(application: FastAPI):
        bundle = load_evidence_bundle(resolved_dir)
        application.state.bundle = bundle
        yield

    application = FastAPI(
        title="LinkSieve API",
        version=__version__,
        description=(
            "Offline defensive URL review-capacity analytics API. "
            "No raw URLs, domain names, or runtime network requests."
        ),
        lifespan=lifespan,
    )

    application.add_middleware(
        CORSMiddleware,
        allow_origins=[
            "http://localhost:5173",
            "http://127.0.0.1:5173",
            "http://localhost:4173",
            "http://127.0.0.1:4173",
        ],
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["*"],
        expose_headers=["X-Run-Id", "X-Evidence-Version", "X-Total-Rows", "Content-Disposition"],
    )

    def get_bundle() -> EvidenceBundle:
        bundle: EvidenceBundle | None = getattr(application.state, "bundle", None)
        if bundle is None:
            try:
                bundle = load_evidence_bundle(resolved_dir)
                application.state.bundle = bundle
            except EvidenceIntegrityError as exc:
                raise HTTPException(status_code=503, detail=str(exc)) from exc
        return bundle

    @application.get("/health", response_model=HealthResponse)
    def health(bundle: EvidenceBundle = Depends(get_bundle)) -> HealthResponse:
        return HealthResponse(
            status="ok",
            service="link-sieve",
            version=__version__,
            evidence_version=bundle.evidence_version,
            integrity_ok=True,
            test_rows=bundle.row_count,
            phishing_rows=bundle.phishing_count,
            legitimate_rows=bundle.legitimate_count,
            models_loaded=list(MODEL_IDS),
            runtime_network_requests=False,
        )

    @application.get("/api/meta", response_model=MetaResponse)
    def metadata(bundle: EvidenceBundle = Depends(get_bundle)) -> MetaResponse:
        default_req = ScenarioRequest()
        return MetaResponse(
            service="link-sieve",
            version=__version__,
            evidence_version=bundle.evidence_version,
            source=bundle.manifest["source"],
            label_mapping=bundle.manifest["label_mapping"],
            models=[{"id": m_id, "label": MODEL_LABELS[m_id]} for m_id in MODEL_IDS],
            features=bundle.manifest.get("features", {}),
            filter_options={k: list(v) for k, v in FILTER_OPTIONS.items()},
            filter_facets=bundle.filter_facets,
            default_scenario=default_req.normalized_dict(),
            limitations=list(LIMITATIONS),
            split_summary=bundle.split_audit.get("splits", {}),
            artifact_hashes=bundle.manifest["artifact_hashes"],
        )

    @application.get("/api/eda")
    def eda(bundle: EvidenceBundle = Depends(get_bundle)) -> dict[str, Any]:
        return bundle.eda

    @application.get("/api/splits")
    def splits(bundle: EvidenceBundle = Depends(get_bundle)) -> dict[str, Any]:
        return bundle.split_audit

    @application.get("/api/models")
    def models(bundle: EvidenceBundle = Depends(get_bundle)) -> dict[str, Any]:
        return bundle.metrics

    @application.get("/api/plan", response_model=Plan)
    def plan(
        target: int = Query(default=90, ge=1, le=100),
        request: ScenarioRequest = Depends(_parse_query_scenario),
        bundle: EvidenceBundle = Depends(get_bundle),
    ) -> Plan:
        return evaluate_plan(bundle, request, target)

    @application.post("/api/scenario", response_model=ScenarioSummaryResponse)
    def scenario_post(
        request: ScenarioRequest,
        bundle: EvidenceBundle = Depends(get_bundle),
    ) -> ScenarioSummaryResponse:
        return evaluate_scenario(bundle, request)

    @application.get("/api/scenario", response_model=ScenarioSummaryResponse)
    def scenario_get(
        request: ScenarioRequest = Depends(_parse_query_scenario),
        bundle: EvidenceBundle = Depends(get_bundle),
    ) -> ScenarioSummaryResponse:
        return evaluate_scenario(bundle, request)

    @application.get("/api/scenario/curve", response_model=CaptureCurveResponse)
    def scenario_curve(
        points: int = Query(default=100, ge=10, le=250),
        request: ScenarioRequest = Depends(_parse_query_scenario),
        bundle: EvidenceBundle = Depends(get_bundle),
    ) -> CaptureCurveResponse:
        return evaluate_capture_curve(bundle, request, points=points)

    @application.get("/api/scenario/distribution", response_model=ScoreDistributionResponse)
    def scenario_distribution(
        bins: int = Query(default=20, ge=5, le=50),
        request: ScenarioRequest = Depends(_parse_query_scenario),
        bundle: EvidenceBundle = Depends(get_bundle),
    ) -> ScoreDistributionResponse:
        return evaluate_score_distribution(bundle, request, bins=bins)

    @application.get("/api/scenario/queue", response_model=QueueResponse)
    def scenario_queue(
        decision_filter: DecisionFilter = Query(default="all"),
        outcome: OutcomeKind | None = Query(default=None),
        offset: int = Query(default=0, ge=0),
        limit: int = Query(default=DEFAULT_QUEUE_LIMIT, ge=1, le=MAX_QUEUE_LIMIT),
        request: ScenarioRequest = Depends(_parse_query_scenario),
        bundle: EvidenceBundle = Depends(get_bundle),
    ) -> QueueResponse:
        return evaluate_queue(
            bundle,
            request,
            decision_filter=decision_filter,
            outcome=outcome,
            offset=offset,
            limit=limit,
        )

    @application.get("/api/report.pdf", response_class=Response)
    def brief(
        target: int = Query(default=90, ge=1, le=100),
        request: ScenarioRequest = Depends(_parse_query_scenario),
        bundle: EvidenceBundle = Depends(get_bundle),
    ) -> Response:
        plan = evaluate_plan(bundle, request, target)
        return Response(render_brief(bundle, request, plan), media_type="application/pdf",
                        headers={"X-Run-Id": plan.scenario.run.run_id,
                                 "Content-Disposition": f'attachment; filename="{plan.plan_id}.pdf"'})

    @application.get("/api/scenario/export.csv")
    def scenario_export_csv(
        decision_filter: DecisionFilter = Query(default="all"),
        request: ScenarioRequest = Depends(_parse_query_scenario),
        bundle: EvidenceBundle = Depends(get_bundle),
    ) -> StreamingResponse:
        run_info, stream = iter_queue_csv(bundle, request, decision_filter=decision_filter)
        filename = f"link_sieve_queue_{run_info.run_id}_{request.ranker}.csv"
        return StreamingResponse(
            stream,
            media_type="text/csv; charset=utf-8",
            headers={
                "Content-Disposition": f'attachment; filename="{filename}"',
                "X-Run-Id": run_info.run_id,
                "X-Evidence-Version": run_info.evidence_version,
                "X-Total-Rows": str(run_info.cohort_rows),
            },
        )

    dist = Path(__file__).resolve().parents[2] / "web" / "dist"
    if (dist / "index.html").is_file():
        application.mount("/", StaticFiles(directory=dist, html=True), name="web")

    return application


app = create_app()
