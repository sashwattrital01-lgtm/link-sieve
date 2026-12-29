"""Verified offline evidence bundle loader and integrity validator."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from link_sieve.config import DEFAULT_ARTIFACTS_DIR, FILTER_OPTIONS

FORBIDDEN_EVIDENCE_COLUMNS = frozenset(
    {
        "url",
        "raw_url",
        "domain",
        "hostname",
        "host",
        "tld",
        "registrable_domain",
        "subdomain",
        "filename",
    }
)

REQUIRED_EVIDENCE_COLUMNS = frozenset(
    {
        "matched",
        "row_id",
        "score_hist_gbdt",
        "score_logreg",
        "is_phishing",
        "scheme",
        "host_kind",
        "length_band",
        "subdomain_band",
        "path_depth_band",
        "has_query",
        "has_digits_in_host",
        "has_encoded_chars",
        "has_at_symbol",
        "host_is_ip",
        "url_length",
        "subdomain_count",
        "path_depth",
        "digit_ratio",
    }
)


class EvidenceIntegrityError(RuntimeError):
    """Raised when published artifacts are missing, tampered, or fail schema checks."""


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


@dataclass(frozen=True)
class EvidenceBundle:
    """Immutable verified in-memory evidence store backed by compact derived artifacts."""

    artifacts_dir: Path
    manifest: dict[str, Any]
    eda: dict[str, Any]
    split_audit: dict[str, Any]
    metrics: dict[str, Any]
    frame: pd.DataFrame
    row_id_array: np.ndarray
    row_id_rank: np.ndarray
    truth: np.ndarray
    scores: dict[str, np.ndarray]
    filter_facets: dict[str, list[dict[str, Any]]]

    @property
    def evidence_version(self) -> str:
        return str(self.manifest["evidence_version"])

    @property
    def row_count(self) -> int:
        return len(self.truth)

    @property
    def phishing_count(self) -> int:
        return int(self.truth.sum())

    @property
    def legitimate_count(self) -> int:
        return int(len(self.truth) - self.truth.sum())


def load_evidence_bundle(artifacts_dir: Path | None = None) -> EvidenceBundle:
    """Load and cryptographically verify all artifacts before serving requests."""
    root = Path(artifacts_dir or DEFAULT_ARTIFACTS_DIR).resolve()
    manifest_path = root / "manifest.json"
    if not manifest_path.exists():
        raise EvidenceIntegrityError(
            f"Missing evidence manifest: {manifest_path}. Run 'link-sieve build --mode cold' first."
        )

    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise EvidenceIntegrityError(f"Malformed manifest.json: {exc}") from exc

    required_manifest_keys = ("evidence_version", "artifact_hashes", "source", "label_mapping")
    for key in required_manifest_keys:
        if key not in manifest:
            raise EvidenceIntegrityError(f"manifest.json missing required key '{key}'.")

    artifact_hashes: dict[str, str] = manifest["artifact_hashes"]
    expected_files = {"eda.json", "split_audit.json", "metrics.json", "test_evidence.csv.gz"}
    missing_entries = expected_files - set(artifact_hashes.keys())
    if missing_entries:
        raise EvidenceIntegrityError(
            f"manifest.json missing artifact hash entries: {sorted(missing_entries)}"
        )

    for rel_name, expected_digest in artifact_hashes.items():
        rel_path = Path(rel_name)
        if rel_path.is_absolute() or ".." in rel_path.parts:
            raise EvidenceIntegrityError(f"Unsafe artifact path in manifest: {rel_name}")
        target = (root / rel_path).resolve()
        if not target.exists() or not target.is_file():
            raise EvidenceIntegrityError(f"Artifact listed in manifest is missing: {rel_name}")
        actual_digest = _sha256_file(target)
        if actual_digest != str(expected_digest).strip().lower():
            raise EvidenceIntegrityError(
                f"SHA-256 mismatch for artifact '{rel_name}': "
                f"expected {expected_digest}, got {actual_digest}."
            )

    eda = json.loads((root / "eda.json").read_text(encoding="utf-8"))
    split_audit = json.loads((root / "split_audit.json").read_text(encoding="utf-8"))
    metrics = json.loads((root / "metrics.json").read_text(encoding="utf-8"))

    evidence_path = root / "test_evidence.csv.gz"
    frame = pd.read_csv(evidence_path, compression="gzip")

    lower_cols = {c.lower() for c in frame.columns}
    forbidden_present = lower_cols & FORBIDDEN_EVIDENCE_COLUMNS
    if forbidden_present:
        raise EvidenceIntegrityError(
            f"Forbidden raw/identity columns present in evidence: {sorted(forbidden_present)}"
        )

    missing_cols = REQUIRED_EVIDENCE_COLUMNS - set(frame.columns)
    if missing_cols:
        raise EvidenceIntegrityError(
            f"test_evidence.csv.gz missing required columns: {sorted(missing_cols)}"
        )

    if frame["row_id"].isna().any() or not frame["row_id"].is_unique:
        raise EvidenceIntegrityError("Evidence row_id column must be non-null and unique.")

    # Verify expected row count against manifest if present.
    expected_rows = manifest.get("test_evidence_rows")
    if expected_rows is not None and len(frame) != int(expected_rows):
        raise EvidenceIntegrityError(
            f"Row count mismatch: manifest expects {expected_rows}, got {len(frame)}."
        )

    truth_vals = frame["is_phishing"].to_numpy(dtype=np.int8)
    if not np.isin(truth_vals, (0, 1)).all():
        raise EvidenceIntegrityError("is_phishing column must contain only 0 and 1.")

    score_gbdt = frame["score_hist_gbdt"].to_numpy(dtype=np.float64)
    score_logreg = frame["score_logreg"].to_numpy(dtype=np.float64)
    for name, arr in (("score_hist_gbdt", score_gbdt), ("score_logreg", score_logreg)):
        if not np.isfinite(arr).all() or (arr < 0.0).any() or (arr > 1.0).any():
            raise EvidenceIntegrityError(f"{name} must contain finite values within [0, 1].")

    # Normalize bool columns cleanly.
    for bcol in ("has_query", "has_digits_in_host", "has_encoded_chars", "has_at_symbol", "host_is_ip"):
        frame[bcol] = frame[bcol].astype(bool)

    # Precompute deterministic lexicographic rank of row_id for fast tie-breaking.
    row_id_array = frame["row_id"].astype(str).to_numpy()
    order = np.argsort(row_id_array, kind="mergesort")
    row_id_rank = np.empty(len(row_id_array), dtype=np.int32)
    row_id_rank[order] = np.arange(len(row_id_array), dtype=np.int32)

    # Compute filter facets across the full test cohort.
    facets: dict[str, list[dict[str, Any]]] = {}
    for col, allowed in FILTER_OPTIONS.items():
        series = frame[col].astype(str)
        counts = series.value_counts().to_dict()
        phish_counts = series[truth_vals == 1].value_counts().to_dict()
        facets[col] = [
            {
                "value": val,
                "count": int(counts.get(val, 0)),
                "phishing_count": int(phish_counts.get(val, 0)),
            }
            for val in allowed
        ]
    for bcol in ("has_query", "has_digits_in_host"):
        series = frame[bcol].to_numpy(dtype=bool)
        facets[bcol] = [
            {
                "value": True,
                "count": int(series.sum()),
                "phishing_count": int(truth_vals[series].sum()),
            },
            {
                "value": False,
                "count": int((~series).sum()),
                "phishing_count": int(truth_vals[~series].sum()),
            },
        ]

    return EvidenceBundle(
        artifacts_dir=root,
        manifest=manifest,
        eda=eda,
        split_audit=split_audit,
        metrics=metrics,
        frame=frame.reset_index(drop=True),
        row_id_array=row_id_array,
        row_id_rank=row_id_rank,
        truth=truth_vals,
        scores={
            "hist_gbdt": score_gbdt,
            "logreg": score_logreg,
        },
        filter_facets=facets,
    )
