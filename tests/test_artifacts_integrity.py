"""Offline integrity, split-audit, privacy, and ROC-free checks on committed artifacts."""

from __future__ import annotations

import json
import re
import shutil
from pathlib import Path

import numpy as np
import pytest

from link_sieve.config import DEFAULT_ARTIFACTS_DIR
from link_sieve.evidence import (
    FORBIDDEN_EVIDENCE_COLUMNS,
    EvidenceIntegrityError,
    load_evidence_bundle,
)


def _walk_keys(obj: object) -> set[str]:
    keys: set[str] = set()
    if isinstance(obj, dict):
        for k, v in obj.items():
            keys.add(str(k).lower())
            keys.update(_walk_keys(v))
    elif isinstance(obj, list):
        for item in obj:
            keys.update(_walk_keys(item))
    return keys


def test_committed_artifacts_verify_and_have_zero_overlap() -> None:
    bundle = load_evidence_bundle(DEFAULT_ARTIFACTS_DIR)
    assert bundle.row_count > 10_000
    assert bundle.phishing_count > 0
    assert bundle.legitimate_count > 0
    assert bundle.evidence_version.startswith("ev_")

    # Explicit label orientation check: source label 0 is phishing (positive class 1).
    lm = bundle.manifest["label_mapping"]
    assert lm["raw_phishing"] == 0
    assert lm["raw_legitimate"] == 1
    assert "is_phishing=1" in lm["modeled_positive_class"]

    # Zero registrable-domain overlap across train, val, and test.
    overlaps = bundle.split_audit["pairwise_group_overlap"]
    assert overlaps["train_val"] == 0
    assert overlaps["train_test"] == 0
    assert overlaps["val_test"] == 0
    assert bundle.split_audit["zero_overlap_verified"] is True
    assert bundle.split_audit["splits"]["test"]["rows"] == bundle.row_count


def test_manifest_tamper_fails_loudly(tmp_path: Path) -> None:
    copy_dir = tmp_path / "artifacts"
    shutil.copytree(DEFAULT_ARTIFACTS_DIR, copy_dir)
    # Tamper with one byte of eda.json.
    eda_path = copy_dir / "eda.json"
    eda_path.write_text(eda_path.read_text(encoding="utf-8") + " ", encoding="utf-8")
    with pytest.raises(EvidenceIntegrityError, match="SHA-256 mismatch"):
        load_evidence_bundle(copy_dir)


def test_missing_manifest_fails_loudly(tmp_path: Path) -> None:
    with pytest.raises(EvidenceIntegrityError, match="Missing evidence manifest"):
        load_evidence_bundle(tmp_path)


def test_artifacts_contain_no_raw_urls_or_domains() -> None:
    bundle = load_evidence_bundle(DEFAULT_ARTIFACTS_DIR)
    lower_cols = {c.lower() for c in bundle.frame.columns}
    assert lower_cols.isdisjoint(FORBIDDEN_EVIDENCE_COLUMNS)

    # Check every string column of test_evidence for URL/domain leakage.
    url_pattern = re.compile(r"(?:https?://|www\.|\.(?:com|org|net|edu|gov|io)\b)", re.IGNORECASE)
    for col in bundle.frame.select_dtypes(include=["object", "string"]).columns:
        sample_hits = bundle.frame[col].astype(str).str.contains(url_pattern, na=False).sum()
        assert int(sample_hits) == 0, f"Unexpected URL/domain pattern in column '{col}'"

    # Check opaque row_id format strictly matches ls_<16hex>.
    assert bundle.frame["row_id"].astype(str).str.match(r"^ls_[0-9a-f]{16}$").all()

    # Verify EDA documents duplicates, conflicts, exclusions, and collection bias.
    eda = bundle.eda
    assert eda["row_quality"]["raw_rows"] > eda["row_quality"]["modeled_rows"]
    assert "conflicting_label_urls" in eda["row_quality"]
    assert len(eda["feature_exclusions"]["excluded_source_columns"]) >= 50
    assert eda["temporal_coverage"]["has_observation_timestamps"] is False
    assert eda["collection_bias_audit"]["by_scheme"]


def test_metrics_are_roc_free_and_sane() -> None:
    bundle = load_evidence_bundle(DEFAULT_ARTIFACTS_DIR)
    all_keys = _walk_keys(bundle.metrics)
    assert not any("roc" in key for key in all_keys), f"ROC key found in metrics: {all_keys}"

    for model_id in ("hist_gbdt", "logreg"):
        model_info = bundle.metrics["models"][model_id]
        test_ap = model_info["test"]["average_precision"]
        val_ap = model_info["validation"]["average_precision"]
        assert test_ap is not None and 0.85 <= test_ap <= 1.0
        assert val_ap is not None and 0.85 <= val_ap <= 1.0
        assert 0.0 <= model_info["test"]["brier_score"] <= 0.25
        scores = bundle.scores[model_id]
        assert np.isfinite(scores).all()
        assert (scores >= 0.0).all() and (scores <= 1.0).all()
        # Both sensitivity slice tables are populated.
        assert model_info["test_slices"]["https_with_www_only"]["rows"] > 0

    # Ensure raw manifest JSON is valid and contains attribution.
    manifest_raw = json.loads((DEFAULT_ARTIFACTS_DIR / "manifest.json").read_text(encoding="utf-8"))
    assert manifest_raw["source"]["license"] == "CC BY 4.0"
