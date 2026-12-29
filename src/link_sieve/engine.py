"""Typed scenario evaluation engine: ranking, capacity, capture curves, queue, and CSV."""

from __future__ import annotations

import csv
import hashlib
import io
import json
import math
from datetime import date
from typing import Any, Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from link_sieve.config import (
    DEFAULT_DAILY_SLOTS,
    DEFAULT_END_DATE,
    DEFAULT_QUEUE_LIMIT,
    DEFAULT_RANKER,
    DEFAULT_START_DATE,
    DEFAULT_THRESHOLD,
    MAX_DAILY_SLOTS,
    MAX_DATE_SPAN_DAYS,
    MAX_QUEUE_LIMIT,
    MODEL_IDS,
    MODEL_LABELS,
)
from link_sieve.evidence import EvidenceBundle

RankerId = Literal["hist_gbdt", "logreg"]
SchemeFilter = Literal["https", "http", "other"]
HostKindFilter = Literal["domain", "ip", "other"]
LengthBandFilter = Literal["short", "medium", "long", "very_long"]
SubdomainBandFilter = Literal["none", "single", "multi"]
PathDepthBandFilter = Literal["root", "shallow", "deep"]
DecisionKind = Literal["selected", "deferred_capacity", "below_threshold"]
DecisionFilter = Literal["all", "selected", "deferred_capacity", "below_threshold"]
OutcomeKind = Literal["tp", "fp", "fn", "tn"]
TruthLabel = Literal["phishing", "legitimate"]


class ScenarioFilters(BaseModel):
    """Segment filters over anonymous structural URL descriptors."""

    model_config = ConfigDict(extra="forbid")

    scheme: list[SchemeFilter] = Field(default_factory=list)
    host_kind: list[HostKindFilter] = Field(default_factory=list)
    length_band: list[LengthBandFilter] = Field(default_factory=list)
    subdomain_band: list[SubdomainBandFilter] = Field(default_factory=list)
    path_depth_band: list[PathDepthBandFilter] = Field(default_factory=list)
    matched: bool = False
    has_query: bool | None = None
    has_digits_in_host: bool | None = None

    def normalized(self) -> dict[str, Any]:
        return {
            "scheme": sorted(set(self.scheme)),
            "host_kind": sorted(set(self.host_kind)),
            "length_band": sorted(set(self.length_band)),
            "subdomain_band": sorted(set(self.subdomain_band)),
            "path_depth_band": sorted(set(self.path_depth_band)),
            "has_query": self.has_query,
            "matched": self.matched,
            "has_digits_in_host": self.has_digits_in_host,
        }


class ScenarioRequest(BaseModel):
    """Validated review-capacity scenario request shared by all endpoints."""

    model_config = ConfigDict(extra="forbid")

    start_date: date = Field(default_factory=lambda: date.fromisoformat(DEFAULT_START_DATE))
    end_date: date = Field(default_factory=lambda: date.fromisoformat(DEFAULT_END_DATE))
    daily_slots: int = Field(default=DEFAULT_DAILY_SLOTS, ge=1, le=MAX_DAILY_SLOTS)
    threshold: float = Field(default=DEFAULT_THRESHOLD, ge=0.0, le=1.0)
    ranker: RankerId = DEFAULT_RANKER
    filters: ScenarioFilters = Field(default_factory=ScenarioFilters)

    @field_validator("threshold")
    @classmethod
    def check_finite_threshold(cls, value: float) -> float:
        if not math.isfinite(value):
            raise ValueError("threshold must be finite.")
        return round(float(value), 6)

    @model_validator(mode="after")
    def check_date_span(self) -> ScenarioRequest:
        if self.end_date < self.start_date:
            raise ValueError("end_date must be on or after start_date.")
        span = (self.end_date - self.start_date).days + 1
        if span > MAX_DATE_SPAN_DAYS:
            raise ValueError(f"Date span ({span} days) exceeds max allowed ({MAX_DATE_SPAN_DAYS}).")
        return self

    @property
    def inclusive_days(self) -> int:
        return (self.end_date - self.start_date).days + 1

    @property
    def budget(self) -> int:
        return self.inclusive_days * self.daily_slots

    def normalized_dict(self) -> dict[str, Any]:
        return {
            "start_date": self.start_date.isoformat(),
            "end_date": self.end_date.isoformat(),
            "daily_slots": int(self.daily_slots),
            "threshold": round(float(self.threshold), 6),
            "ranker": self.ranker,
            "filters": self.filters.normalized(),
        }


class RateMetric(BaseModel):
    """Explicit rate with numerator, denominator, and defined flag."""

    value: float | None
    numerator: int
    denominator: int
    defined: bool


class UnselectedBreakdown(BaseModel):
    """Breakdown of unselected rows (never labeled safe)."""

    below_threshold_total: int
    below_threshold_phishing: int
    below_threshold_legitimate: int
    deferred_capacity_total: int
    deferred_capacity_phishing: int
    deferred_capacity_legitimate: int


class ModelScenarioSummary(BaseModel):
    """Confusion counts, rates, and capacity summary for one model on the filtered cohort."""

    model_id: RankerId
    model_label: str
    cohort_rows: int
    total_phishing: int
    total_legitimate: int
    budget: int
    eligible_count: int
    selected_count: int
    unselected_count: int
    effective_cutoff_score: float | None
    tp: int
    fp: int
    fn: int
    tn: int
    unselected_breakdown: UnselectedBreakdown
    precision: RateMetric
    recall: RateMetric
    false_alarm_rate: RateMetric
    selection_rate: RateMetric
    phishing_prevalence: RateMetric
    capacity_utilization: RateMetric
    capture_vs_random: RateMetric
    binding_constraint: Literal["empty_cohort", "threshold", "capacity", "both_satisfied"]


class ModelDeltaSummary(BaseModel):
    """Comparison of Histogram Gradient Boosting minus Logistic Regression on identical cohort."""

    primary_model: RankerId
    baseline_model: RankerId
    delta_phishing_captured: int
    delta_legitimate_referred: int
    delta_selected: int
    delta_precision: float | None
    delta_recall: float | None
    delta_false_alarm_rate: float | None


class ScenarioRunInfo(BaseModel):
    """Reproducible run identifier and normalized scenario parameters."""

    run_id: str
    evidence_version: str
    start_date: str
    end_date: str
    inclusive_days: int
    daily_slots: int
    budget: int
    threshold: float
    ranker: RankerId
    filters: dict[str, Any]
    cohort_rows: int
    cohort_phishing: int
    cohort_legitimate: int
    total_test_rows: int


class ScenarioSummaryResponse(BaseModel):
    """Full scenario summary comparing both models on the identical filtered cohort and budget."""

    run: ScenarioRunInfo
    models: dict[RankerId, ModelScenarioSummary]
    comparison: ModelDeltaSummary
    unreviewed_notice: str = (
        "Unselected links are unreviewed (below threshold or deferred by capacity), never safe."
    )


class CaptureCurvePoint(BaseModel):
    """Single point on a ROC-free capacity/capture curve."""

    rank_k: int
    cohort_fraction: float
    phishing_captured: int
    legitimate_referred: int
    recall: float | None
    precision: float | None
    false_alarm_rate: float | None


class CaptureCurveResponse(BaseModel):
    """ROC-free capture curves for both rankers plus random and oracle reference lines."""

    run: ScenarioRunInfo
    curve_type: Literal["capture_at_capacity_roc_free"] = "capture_at_capacity_roc_free"
    models: dict[RankerId, list[CaptureCurvePoint]]
    baseline_random: list[dict[str, float | int]]
    oracle_upper_bound: list[dict[str, float | int]]
    markers: dict[str, Any]


class ScoreBin(BaseModel):
    """Histogram bin of model scores split by ground truth."""

    bin_start: float
    bin_end: float
    phishing_count: int
    legitimate_count: int
    total_count: int


class ScoreDistributionResponse(BaseModel):
    """Score distributions for both models on the exact same filtered cohort."""

    run: ScenarioRunInfo
    bin_count: int
    threshold: float
    models: dict[RankerId, list[ScoreBin]]


class QueueRow(BaseModel):
    """Single anonymous row from the deterministic ordered review queue."""

    rank: int
    row_id: str
    score: float
    other_model_score: float
    decision: DecisionKind
    truth: TruthLabel
    is_phishing: int
    outcome: OutcomeKind
    scheme: str
    host_kind: str
    length_band: str
    subdomain_band: str
    path_depth_band: str
    url_length: int
    subdomain_count: int
    path_depth: int
    digit_ratio: float
    has_query: bool
    has_digits_in_host: bool
    has_encoded_chars: bool
    has_at_symbol: bool
    host_is_ip: bool


class QueueResponse(BaseModel):
    """Paginated deterministic review queue matching the scenario run."""

    run: ScenarioRunInfo
    ranker: RankerId
    other_ranker: RankerId
    decision_filter: DecisionFilter
    offset: int
    limit: int
    total_matching: int
    rows: list[QueueRow]


def compute_rate(numerator: int, denominator: int, decimals: int = 6) -> RateMetric:
    """Build a RateMetric with explicit null/defined=False for zero denominators."""
    num = int(numerator)
    den = int(denominator)
    if den <= 0:
        return RateMetric(value=None, numerator=num, denominator=den, defined=False)
    return RateMetric(
        value=round(num / den, decimals),
        numerator=num,
        denominator=den,
        defined=True,
    )


def compute_run_id(evidence_version: str, request: ScenarioRequest) -> str:
    """Compute a deterministic, order-independent run ID from evidence version and inputs."""
    payload = {
        "evidence_version": evidence_version,
        "inputs": request.normalized_dict(),
    }
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    digest = hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]
    return f"run_{digest}"


def build_filter_indices(bundle: EvidenceBundle, filters: ScenarioFilters) -> np.ndarray:
    """Return integer row indices in the test bundle matching the segment filters."""
    n = bundle.row_count
    mask = np.ones(n, dtype=bool)
    frame = bundle.frame
    norm = filters.normalized()

    for col in ("scheme", "host_kind", "length_band", "subdomain_band", "path_depth_band"):
        selected_vals = norm[col]
        if selected_vals:
            mask &= frame[col].isin(selected_vals).to_numpy(dtype=bool)

    if norm["matched"]:
        mask &= frame["matched"].to_numpy(dtype=bool)

    if norm["has_query"] is not None:
        mask &= frame["has_query"].to_numpy(dtype=bool) == bool(norm["has_query"])
    if norm["has_digits_in_host"] is not None:
        mask &= frame["has_digits_in_host"].to_numpy(dtype=bool) == bool(
            norm["has_digits_in_host"]
        )

    return np.flatnonzero(mask)


def rank_subset(
    bundle: EvidenceBundle,
    indices: np.ndarray,
    model_id: RankerId,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Deterministically rank filtered rows by (score DESC, row_id ASC), label-independently.

    Returns (ranked_bundle_indices, ranked_scores, ranked_truth).
    """
    if len(indices) == 0:
        return (
            np.empty(0, dtype=np.int64),
            np.empty(0, dtype=np.float64),
            np.empty(0, dtype=np.int8),
        )
    sub_scores = bundle.scores[model_id][indices]
    sub_id_rank = bundle.row_id_rank[indices]
    # lexsort sorts by the LAST key first: primary = -score, tie-break = row_id ASC.
    perm = np.lexsort((sub_id_rank, -sub_scores))
    ranked_idx = indices[perm]
    return ranked_idx, sub_scores[perm], bundle.truth[ranked_idx]


def _build_run_info(
    bundle: EvidenceBundle,
    request: ScenarioRequest,
    indices: np.ndarray,
) -> ScenarioRunInfo:
    phish = int(bundle.truth[indices].sum()) if len(indices) > 0 else 0
    total = len(indices)
    return ScenarioRunInfo(
        run_id=compute_run_id(bundle.evidence_version, request),
        evidence_version=bundle.evidence_version,
        start_date=request.start_date.isoformat(),
        end_date=request.end_date.isoformat(),
        inclusive_days=request.inclusive_days,
        daily_slots=request.daily_slots,
        budget=request.budget,
        threshold=request.threshold,
        ranker=request.ranker,
        filters=request.filters.normalized(),
        cohort_rows=total,
        cohort_phishing=phish,
        cohort_legitimate=total - phish,
        total_test_rows=bundle.row_count,
    )


def _summarize_model(
    model_id: RankerId,
    ranked_scores: np.ndarray,
    ranked_truth: np.ndarray,
    threshold: float,
    budget: int,
) -> ModelScenarioSummary:
    cohort_rows = len(ranked_truth)
    total_phish = int(ranked_truth.sum()) if cohort_rows > 0 else 0
    total_legit = cohort_rows - total_phish

    if cohort_rows == 0:
        empty_rate = compute_rate(0, 0)
        return ModelScenarioSummary(
            model_id=model_id,
            model_label=MODEL_LABELS[model_id],
            cohort_rows=0,
            total_phishing=0,
            total_legitimate=0,
            budget=budget,
            eligible_count=0,
            selected_count=0,
            unselected_count=0,
            effective_cutoff_score=None,
            tp=0,
            fp=0,
            fn=0,
            tn=0,
            unselected_breakdown=UnselectedBreakdown(
                below_threshold_total=0,
                below_threshold_phishing=0,
                below_threshold_legitimate=0,
                deferred_capacity_total=0,
                deferred_capacity_phishing=0,
                deferred_capacity_legitimate=0,
            ),
            precision=empty_rate,
            recall=empty_rate,
            false_alarm_rate=empty_rate,
            selection_rate=empty_rate,
            phishing_prevalence=empty_rate,
            capacity_utilization=compute_rate(0, budget),
            capture_vs_random=empty_rate,
            binding_constraint="empty_cohort",
        )

    # Because ranked_scores is sorted descending, eligible rows are a contiguous prefix.
    eligible_mask = ranked_scores >= threshold
    eligible_count = int(eligible_mask.sum())
    selected_count = min(budget, eligible_count)
    unselected_count = cohort_rows - selected_count

    sel_truth = ranked_truth[:selected_count]
    def_truth = ranked_truth[selected_count:eligible_count]
    low_truth = ranked_truth[eligible_count:]

    tp = int(sel_truth.sum())
    fp = selected_count - tp
    def_phish = int(def_truth.sum())
    def_legit = len(def_truth) - def_phish
    low_phish = int(low_truth.sum())
    low_legit = len(low_truth) - low_phish
    fn = def_phish + low_phish
    tn = def_legit + low_legit

    effective_cutoff = (
        round(float(ranked_scores[selected_count - 1]), 6) if selected_count > 0 else None
    )

    precision = compute_rate(tp, selected_count)
    recall = compute_rate(tp, total_phish)
    fpr = compute_rate(fp, total_legit)
    sel_rate = compute_rate(selected_count, cohort_rows)
    prevalence = compute_rate(total_phish, cohort_rows)
    cap_util = compute_rate(selected_count, budget)

    if recall.defined and sel_rate.defined and sel_rate.value and sel_rate.value > 0:
        lift = RateMetric(
            value=round((tp * cohort_rows) / (total_phish * selected_count), 6),
            numerator=tp * cohort_rows,
            denominator=total_phish * selected_count,
            defined=True,
        )
    else:
        lift = RateMetric(value=None, numerator=0, denominator=0, defined=False)

    if eligible_count > budget:
        binding: Literal["empty_cohort", "threshold", "capacity", "both_satisfied"] = "capacity"
    elif eligible_count < cohort_rows:
        binding = "threshold"
    else:
        binding = "both_satisfied"

    return ModelScenarioSummary(
        model_id=model_id,
        model_label=MODEL_LABELS[model_id],
        cohort_rows=cohort_rows,
        total_phishing=total_phish,
        total_legitimate=total_legit,
        budget=budget,
        eligible_count=eligible_count,
        selected_count=selected_count,
        unselected_count=unselected_count,
        effective_cutoff_score=effective_cutoff,
        tp=tp,
        fp=fp,
        fn=fn,
        tn=tn,
        unselected_breakdown=UnselectedBreakdown(
            below_threshold_total=len(low_truth),
            below_threshold_phishing=low_phish,
            below_threshold_legitimate=low_legit,
            deferred_capacity_total=len(def_truth),
            deferred_capacity_phishing=def_phish,
            deferred_capacity_legitimate=def_legit,
        ),
        precision=precision,
        recall=recall,
        false_alarm_rate=fpr,
        selection_rate=sel_rate,
        phishing_prevalence=prevalence,
        capacity_utilization=cap_util,
        capture_vs_random=lift,
        binding_constraint=binding,
    )


def _opt_diff(a: float | None, b: float | None, decimals: int = 6) -> float | None:
    if a is None or b is None:
        return None
    return round(a - b, decimals)


def evaluate_scenario(bundle: EvidenceBundle, request: ScenarioRequest) -> ScenarioSummaryResponse:
    """Evaluate both rankers on the identical filtered cohort and capacity budget."""
    indices = build_filter_indices(bundle, request.filters)
    run_info = _build_run_info(bundle, request, indices)
    summaries: dict[RankerId, ModelScenarioSummary] = {}

    for model_id in MODEL_IDS:
        _, r_scores, r_truth = rank_subset(bundle, indices, model_id)
        summaries[model_id] = _summarize_model(
            model_id, r_scores, r_truth, request.threshold, request.budget
        )

    gbdt = summaries["hist_gbdt"]
    logreg = summaries["logreg"]
    comparison = ModelDeltaSummary(
        primary_model="hist_gbdt",
        baseline_model="logreg",
        delta_phishing_captured=gbdt.tp - logreg.tp,
        delta_legitimate_referred=gbdt.fp - logreg.fp,
        delta_selected=gbdt.selected_count - logreg.selected_count,
        delta_precision=_opt_diff(gbdt.precision.value, logreg.precision.value),
        delta_recall=_opt_diff(gbdt.recall.value, logreg.recall.value),
        delta_false_alarm_rate=_opt_diff(
            gbdt.false_alarm_rate.value, logreg.false_alarm_rate.value
        ),
    )

    return ScenarioSummaryResponse(run=run_info, models=summaries, comparison=comparison)


def _sample_rank_grid(cohort_rows: int, extra_points: list[int], num_bins: int = 100) -> list[int]:
    if cohort_rows <= 0:
        return []
    grid = {0, cohort_rows}
    for step in range(1, num_bins):
        grid.add(round(cohort_rows * step / num_bins))
        # Resolve the first few hundred reviews even on a large test cohort.
        grid.add(round(cohort_rows * (step / num_bins) ** 2))
    for k in extra_points:
        if 0 <= k <= cohort_rows:
            grid.add(int(k))
    return sorted(grid)


def evaluate_capture_curve(
    bundle: EvidenceBundle,
    request: ScenarioRequest,
    points: int = 100,
) -> CaptureCurveResponse:
    """Compute ROC-free capture curves (capture vs review capacity) for both models."""
    indices = build_filter_indices(bundle, request.filters)
    run_info = _build_run_info(bundle, request, indices)
    cohort_rows = len(indices)
    total_phish = run_info.cohort_phishing
    total_legit = run_info.cohort_legitimate

    ranked: dict[RankerId, tuple[np.ndarray, np.ndarray]] = {}
    extra_ks: list[int] = [min(request.budget, cohort_rows)] if cohort_rows > 0 else []
    for model_id in MODEL_IDS:
        _, r_scores, r_truth = rank_subset(bundle, indices, model_id)
        ranked[model_id] = (r_scores, r_truth)
        if cohort_rows > 0:
            extra_ks.append(int((r_scores >= request.threshold).sum()))

    ks = _sample_rank_grid(cohort_rows, extra_ks, num_bins=max(10, min(points, 250)))
    curves: dict[RankerId, list[CaptureCurvePoint]] = {}

    for model_id in MODEL_IDS:
        _, r_truth = ranked[model_id]
        cum_phish = np.concatenate(([0], np.cumsum(r_truth, dtype=np.int64))) if cohort_rows else np.array([0])
        model_points: list[CaptureCurvePoint] = []
        for k in ks:
            tp_k = int(cum_phish[k])
            fp_k = k - tp_k
            model_points.append(
                CaptureCurvePoint(
                    rank_k=k,
                    cohort_fraction=round(k / cohort_rows, 6) if cohort_rows > 0 else 0.0,
                    phishing_captured=tp_k,
                    legitimate_referred=fp_k,
                    recall=round(tp_k / total_phish, 6) if total_phish > 0 else None,
                    precision=round(tp_k / k, 6) if k > 0 else None,
                    false_alarm_rate=round(fp_k / total_legit, 6) if total_legit > 0 else None,
                )
            )
        curves[model_id] = model_points

    baseline_random = [
        {
            "rank_k": k,
            "cohort_fraction": round(k / cohort_rows, 6) if cohort_rows > 0 else 0.0,
            "expected_phishing": round(total_phish * (k / cohort_rows), 2) if cohort_rows > 0 else 0.0,
            "expected_recall": round(k / cohort_rows, 6) if (cohort_rows > 0 and total_phish > 0) else 0.0,
        }
        for k in ks
    ]
    oracle = [
        {
            "rank_k": k,
            "cohort_fraction": round(k / cohort_rows, 6) if cohort_rows > 0 else 0.0,
            "phishing_captured": min(k, total_phish),
            "recall": round(min(k, total_phish) / total_phish, 6) if total_phish > 0 else 0.0,
        }
        for k in ks
    ]

    markers = {
        "budget": request.budget,
        "capped_budget_k": min(request.budget, cohort_rows),
        "threshold": request.threshold,
        "eligible_counts": {
            model_id: int((ranked[model_id][0] >= request.threshold).sum()) if cohort_rows > 0 else 0
            for model_id in MODEL_IDS
        },
    }

    return CaptureCurveResponse(
        run=run_info,
        models=curves,
        baseline_random=baseline_random,
        oracle_upper_bound=oracle,
        markers=markers,
    )


def evaluate_score_distribution(
    bundle: EvidenceBundle,
    request: ScenarioRequest,
    bins: int = 20,
) -> ScoreDistributionResponse:
    """Compute equal-width score histograms on [0, 1] for both models split by truth."""
    bin_count = max(5, min(int(bins), 50))
    edges = np.linspace(0.0, 1.0, bin_count + 1)
    indices = build_filter_indices(bundle, request.filters)
    run_info = _build_run_info(bundle, request, indices)
    sub_truth = bundle.truth[indices]

    model_bins: dict[RankerId, list[ScoreBin]] = {}
    for model_id in MODEL_IDS:
        sub_scores = bundle.scores[model_id][indices]
        if len(indices) == 0:
            phish_hist = np.zeros(bin_count, dtype=np.int64)
            legit_hist = np.zeros(bin_count, dtype=np.int64)
        else:
            phish_hist, _ = np.histogram(sub_scores[sub_truth == 1], bins=edges)
            legit_hist, _ = np.histogram(sub_scores[sub_truth == 0], bins=edges)
        model_bins[model_id] = [
            ScoreBin(
                bin_start=round(float(edges[i]), 4),
                bin_end=round(float(edges[i + 1]), 4),
                phishing_count=int(phish_hist[i]),
                legitimate_count=int(legit_hist[i]),
                total_count=int(phish_hist[i] + legit_hist[i]),
            )
            for i in range(bin_count)
        ]

    return ScoreDistributionResponse(
        run=run_info,
        bin_count=bin_count,
        threshold=request.threshold,
        models=model_bins,
    )


def _decision_codes(
    ranked_scores: np.ndarray,
    threshold: float,
    budget: int,
) -> tuple[int, int]:
    """Return (selected_end, eligible_end) slice boundaries."""
    eligible_end = int((ranked_scores >= threshold).sum()) if len(ranked_scores) > 0 else 0
    selected_end = min(budget, eligible_end)
    return selected_end, eligible_end


def _row_decision(pos: int, selected_end: int, eligible_end: int) -> DecisionKind:
    if pos < selected_end:
        return "selected"
    if pos < eligible_end:
        return "deferred_capacity"
    return "below_threshold"


def _row_outcome(selected: bool, is_phishing: int) -> OutcomeKind:
    if selected and is_phishing == 1:
        return "tp"
    if selected and is_phishing == 0:
        return "fp"
    if not selected and is_phishing == 1:
        return "fn"
    return "tn"


def _safe_csv_cell(value: Any) -> Any:
    """Guard against spreadsheet formula injection in string cells."""
    if isinstance(value, str) and value and value[0] in ("=", "+", "-", "@", "\t", "\r"):
        return f"'{value}"
    return value


def evaluate_queue(
    bundle: EvidenceBundle,
    request: ScenarioRequest,
    *,
    decision_filter: DecisionFilter = "all",
    outcome: OutcomeKind | None = None,
    offset: int = 0,
    limit: int = DEFAULT_QUEUE_LIMIT,
) -> QueueResponse:
    """Return a paginated slice of the deterministic anonymous review queue."""
    bounded_offset = max(0, int(offset))
    bounded_limit = max(1, min(int(limit), MAX_QUEUE_LIMIT))
    indices = build_filter_indices(bundle, request.filters)
    run_info = _build_run_info(bundle, request, indices)
    ranker = request.ranker
    other_ranker: RankerId = "logreg" if ranker == "hist_gbdt" else "hist_gbdt"

    ranked_idx, ranked_scores, ranked_truth = rank_subset(bundle, indices, ranker)
    other_scores = bundle.scores[other_ranker][ranked_idx]
    selected_end, eligible_end = _decision_codes(ranked_scores, request.threshold, request.budget)

    n = len(ranked_idx)
    if decision_filter == "all":
        match_start, match_end = 0, n
    elif decision_filter == "selected":
        match_start, match_end = 0, selected_end
    elif decision_filter == "deferred_capacity":
        match_start, match_end = selected_end, eligible_end
    else:
        match_start, match_end = eligible_end, n

    positions = np.arange(match_start, match_end)
    if outcome:
        selected = positions < selected_end
        positive = ranked_truth[positions] == 1
        positions = positions[(selected == (outcome in {"tp", "fp"})) &
                              (positive == (outcome in {"tp", "fn"}))]
    total_matching = len(positions)

    frame = bundle.frame
    rows: list[QueueRow] = []
    for pos in positions[bounded_offset:bounded_offset + bounded_limit].tolist():
        b_idx = int(ranked_idx[pos])
        r_data = frame.iloc[b_idx]
        is_phish = int(ranked_truth[pos])
        decision = _row_decision(pos, selected_end, eligible_end)
        rows.append(
            QueueRow(
                rank=pos + 1,
                row_id=str(bundle.row_id_array[b_idx]),
                score=round(float(ranked_scores[pos]), 6),
                other_model_score=round(float(other_scores[pos]), 6),
                decision=decision,
                truth="phishing" if is_phish == 1 else "legitimate",
                is_phishing=is_phish,
                outcome=_row_outcome(decision == "selected", is_phish),
                scheme=str(r_data["scheme"]),
                host_kind=str(r_data["host_kind"]),
                length_band=str(r_data["length_band"]),
                subdomain_band=str(r_data["subdomain_band"]),
                path_depth_band=str(r_data["path_depth_band"]),
                url_length=int(r_data["url_length"]),
                subdomain_count=int(r_data["subdomain_count"]),
                path_depth=int(r_data["path_depth"]),
                digit_ratio=round(float(r_data["digit_ratio"]), 6),
                has_query=bool(r_data["has_query"]),
                has_digits_in_host=bool(r_data["has_digits_in_host"]),
                has_encoded_chars=bool(r_data["has_encoded_chars"]),
                has_at_symbol=bool(r_data["has_at_symbol"]),
                host_is_ip=bool(r_data["host_is_ip"]),
            )
        )

    return QueueResponse(
        run=run_info,
        ranker=ranker,
        other_ranker=other_ranker,
        decision_filter=decision_filter,
        offset=bounded_offset,
        limit=bounded_limit,
        total_matching=total_matching,
        rows=rows,
    )


CSV_COLUMNS = (
    "run_id",
    "evidence_version",
    "ranker",
    "rank",
    "row_id",
    "score",
    "other_model_score",
    "threshold",
    "budget",
    "decision",
    "truth",
    "is_phishing",
    "outcome",
    "scheme",
    "host_kind",
    "length_band",
    "subdomain_band",
    "path_depth_band",
    "url_length",
    "subdomain_count",
    "path_depth",
    "digit_ratio",
    "has_query",
    "has_digits_in_host",
    "has_encoded_chars",
    "has_at_symbol",
    "host_is_ip",
)


def iter_queue_csv(
    bundle: EvidenceBundle,
    request: ScenarioRequest,
    *,
    decision_filter: DecisionFilter = "all",
    chunk_size: int = 1000,
) -> tuple[ScenarioRunInfo, Any]:
    """Stream the complete filtered queue as CSV matching the scenario summary identically."""
    indices = build_filter_indices(bundle, request.filters)
    run_info = _build_run_info(bundle, request, indices)
    ranker = request.ranker
    other_ranker: RankerId = "logreg" if ranker == "hist_gbdt" else "hist_gbdt"

    ranked_idx, ranked_scores, ranked_truth = rank_subset(bundle, indices, ranker)
    other_scores = bundle.scores[other_ranker][ranked_idx]
    selected_end, eligible_end = _decision_codes(ranked_scores, request.threshold, request.budget)
    n = len(ranked_idx)

    if decision_filter == "all":
        match_start, match_end = 0, n
    elif decision_filter == "selected":
        match_start, match_end = 0, selected_end
    elif decision_filter == "deferred_capacity":
        match_start, match_end = selected_end, eligible_end
    else:
        match_start, match_end = eligible_end, n

    frame = bundle.frame
    col_scheme = frame["scheme"].to_numpy()
    col_host_kind = frame["host_kind"].to_numpy()
    col_length_band = frame["length_band"].to_numpy()
    col_sub_band = frame["subdomain_band"].to_numpy()
    col_path_band = frame["path_depth_band"].to_numpy()
    col_url_len = frame["url_length"].to_numpy()
    col_sub_cnt = frame["subdomain_count"].to_numpy()
    col_path_depth = frame["path_depth"].to_numpy()
    col_digit_ratio = frame["digit_ratio"].to_numpy()
    col_has_query = frame["has_query"].to_numpy()
    col_has_dig_host = frame["has_digits_in_host"].to_numpy()
    col_has_enc = frame["has_encoded_chars"].to_numpy()
    col_has_at = frame["has_at_symbol"].to_numpy()
    col_is_ip = frame["host_is_ip"].to_numpy()
    row_ids = bundle.row_id_array

    def _generate():
        buf = io.StringIO()
        writer = csv.writer(buf, lineterminator="\n")
        writer.writerow(CSV_COLUMNS)
        yield buf.getvalue()
        buf.seek(0)
        buf.truncate(0)

        for start in range(match_start, match_end, chunk_size):
            end = min(start + chunk_size, match_end)
            for pos in range(start, end):
                b_idx = int(ranked_idx[pos])
                is_phish = int(ranked_truth[pos])
                decision = _row_decision(pos, selected_end, eligible_end)
                writer.writerow(
                    [
                        _safe_csv_cell(run_info.run_id),
                        _safe_csv_cell(run_info.evidence_version),
                        ranker,
                        pos + 1,
                        _safe_csv_cell(str(row_ids[b_idx])),
                        f"{float(ranked_scores[pos]):.6f}",
                        f"{float(other_scores[pos]):.6f}",
                        f"{request.threshold:.6f}",
                        request.budget,
                        decision,
                        "phishing" if is_phish == 1 else "legitimate",
                        is_phish,
                        _row_outcome(decision == "selected", is_phish),
                        _safe_csv_cell(str(col_scheme[b_idx])),
                        _safe_csv_cell(str(col_host_kind[b_idx])),
                        _safe_csv_cell(str(col_length_band[b_idx])),
                        _safe_csv_cell(str(col_sub_band[b_idx])),
                        _safe_csv_cell(str(col_path_band[b_idx])),
                        int(col_url_len[b_idx]),
                        int(col_sub_cnt[b_idx]),
                        int(col_path_depth[b_idx]),
                        f"{float(col_digit_ratio[b_idx]):.6f}",
                        bool(col_has_query[b_idx]),
                        bool(col_has_dig_host[b_idx]),
                        bool(col_has_enc[b_idx]),
                        bool(col_has_at[b_idx]),
                        bool(col_is_ip[b_idx]),
                    ]
                )
            yield buf.getvalue()
            buf.seek(0)
            buf.truncate(0)

    return run_info, _generate()
