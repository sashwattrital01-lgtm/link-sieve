"""Offline ETL, EDA, grouped split audit, model training, and compact artifact generation.

Design constraints:
- Zero URL visits or runtime network calls.
- Source label 0 = phishing (is_phishing=1); source label 1 = legitimate (is_phishing=0).
- Deterministic registrable-domain grouping using tldextract's bundled offline PSL snapshot.
- Structural URL-string features only (no corpus-derived fields, IDs, site content, or domains).
- No hyperparameter search; bounded BLAS/OpenMP thread pools for fast reproducible rebuilds.
- Zero raw URLs, domain names, or TLDs stored in any published artifact.
"""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import os
import platform
import tempfile
import time
import zipfile
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    f1_score,
    log_loss,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from link_sieve.acquire import compute_sha256, download_source_zip
from link_sieve.config import (
    DEFAULT_ARTIFACTS_DIR,
    DEFAULT_MODEL_CACHE_DIR,
    DEFAULT_SOURCE_ZIP,
    DESCRIPTOR_COLUMNS,
    EXPECTED_ZIP_SHA256,
    LABEL_ORIENTATION_DESCRIPTION,
    LIMITATIONS,
    MODEL_IDS,
    MODEL_LABELS,
    NUMERIC_FEATURE_COLUMNS,
    RANDOM_SEED,
    RAW_LABEL_LEGITIMATE,
    RAW_LABEL_PHISHING,
    SOURCE_AUTHORS,
    SOURCE_EXPECTED_CSV,
    SOURCE_LICENSE,
    SOURCE_LICENSE_URL,
    SOURCE_NAME,
    SOURCE_PAGE_URL,
    SOURCE_ZIP_URL,
    apply_bounded_thread_env,
)
from link_sieve.evidence import EvidenceIntegrityError, load_evidence_bundle
from link_sieve.features import (
    extract_features_dataframe,
    get_psl_snapshot_info,
    normalize_url_string,
)

EXCLUDED_SOURCE_COLUMNS_NOTE = (
    "All non-URL columns from PhiUSIIL (including FILENAME, Domain, TLD, URLSimilarityIndex, "
    "CharContinuationRate, TLDLegitimateProb, URLCharProb, HTML/JS/title/DOM counts, and all "
    "precomputed UCI structural columns) are excluded from model features."
)

SENSITIVITY_DROPPED_FEATURES = ("scheme_is_https", "scheme_is_http", "has_www_prefix")


def _atomic_write_bytes(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, path)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise


def _atomic_write_json(path: Path, data: dict[str, Any]) -> str:
    text = json.dumps(data, indent=2, sort_keys=False, ensure_ascii=True) + "\n"
    payload = text.encode("utf-8")
    _atomic_write_bytes(path, payload)
    return hashlib.sha256(payload).hexdigest()


def _load_raw_dataframe(zip_path: Path, csv_member: str) -> pd.DataFrame:
    with zipfile.ZipFile(zip_path, "r") as zf:
        with zf.open(csv_member, "r") as handle:
            # Read only needed raw columns + inspect full header for exclusion audit.
            header_df = pd.read_csv(handle, nrows=0)
            all_columns = list(header_df.columns)
        with zf.open(csv_member, "r") as handle:
            raw_df = pd.read_csv(handle, usecols=["URL", "label"], dtype={"URL": "string"})
    raw_df.attrs["source_columns"] = all_columns
    return raw_df


def _validate_raw_labels(df: pd.DataFrame) -> None:
    unique_labels = set(df["label"].dropna().unique().tolist())
    expected = {RAW_LABEL_PHISHING, RAW_LABEL_LEGITIMATE}
    if not unique_labels.issubset(expected):
        raise ValueError(
            f"Unexpected label values {sorted(unique_labels)}; expected subset of {sorted(expected)}."
        )


def _quantiles_dict(series: pd.Series) -> dict[str, float]:
    qs = series.quantile([0.0, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 0.99, 1.0])
    return {
        "min": round(float(qs.loc[0.0]), 4),
        "p10": round(float(qs.loc[0.1]), 4),
        "p25": round(float(qs.loc[0.25]), 4),
        "p50": round(float(qs.loc[0.5]), 4),
        "p75": round(float(qs.loc[0.75]), 4),
        "p90": round(float(qs.loc[0.9]), 4),
        "p95": round(float(qs.loc[0.95]), 4),
        "p99": round(float(qs.loc[0.99]), 4),
        "max": round(float(qs.loc[1.0]), 4),
        "mean": round(float(series.mean()), 4),
    }


def _crosstab_summary(frame: pd.DataFrame, col: str, target_col: str = "is_phishing") -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    grouped = frame.groupby(col, observed=True)[target_col].agg(["count", "sum"])
    total_all = max(len(frame), 1)
    for key, stats in grouped.iterrows():
        count = int(stats["count"])
        phish = int(stats["sum"])
        legit = count - phish
        rows.append(
            {
                "value": str(key),
                "total": count,
                "share_of_cohort": round(count / total_all, 6),
                "phishing_count": phish,
                "legitimate_count": legit,
                "phishing_rate": round(phish / count, 6) if count > 0 else None,
            }
        )
    return sorted(rows, key=lambda r: r["total"], reverse=True)


def _assign_grouped_splits(
    group_keys: np.ndarray,
    targets: np.ndarray,
    seed: int = RANDOM_SEED,
) -> np.ndarray:
    """Assign each row to 'train' (~70%), 'val' (~15%), or 'test' (~15%) with zero group overlap.

    O(G log G) stratified deterministic hash assignment over unique registrable-domain groups:
    stratifies groups by (majority_phishing, size_bucket) so class prevalence and multi-URL
    groups are evenly balanced across train/val/test without O(G^2) StratifiedGroupKFold overhead.
    """
    gdf = pd.DataFrame({"group_key": group_keys, "y": targets})
    stats = gdf.groupby("group_key", sort=False)["y"].agg(["count", "sum"]).reset_index()
    stats["is_phish_maj"] = (stats["sum"] * 2 >= stats["count"]).astype(np.int8)
    stats["is_multi"] = (stats["count"] > 1).astype(np.int8)
    stats["stratum"] = stats["is_phish_maj"] * 2 + stats["is_multi"]

    # Deterministic seeded order key per unique opaque group_key (already SHA-256 derived).
    salt = f"split:{seed}:".encode()
    order_hashes = [
        hashlib.blake2b(salt + g.encode("utf-8"), digest_size=8).digest()
        for g in stats["group_key"].tolist()
    ]
    stats["order_hash"] = order_hashes

    group_to_split: dict[str, str] = {}
    for _, part in stats.groupby("stratum", sort=True):
        ordered = part.sort_values("order_hash", kind="mergesort")
        n_g = len(ordered)
        test_end = max(1, round(n_g * 0.15)) if n_g >= 3 else 0
        val_end = test_end + (max(1, round(n_g * 0.15)) if n_g >= 3 else 0)
        keys = ordered["group_key"].tolist()
        for idx, key in enumerate(keys):
            if idx < test_end:
                group_to_split[key] = "test"
            elif idx < val_end:
                group_to_split[key] = "val"
            else:
                group_to_split[key] = "train"

    return np.fromiter((group_to_split[g] for g in group_keys.tolist()), dtype=object, count=len(targets))


def _compute_split_audit(
    features_df: pd.DataFrame,
    targets: np.ndarray,
    split_labels: np.ndarray,
    psl_info: dict[str, str],
) -> dict[str, Any]:
    splits_out: dict[str, dict[str, Any]] = {}
    group_sets: dict[str, set[str]] = {}
    all_groups = features_df["group_key"].to_numpy()

    for name in ("train", "val", "test"):
        mask = split_labels == name
        y = targets[mask]
        g = set(all_groups[mask].tolist())
        group_sets[name] = g
        n = int(mask.sum())
        phish = int(y.sum())
        legit = n - phish
        splits_out[name] = {
            "rows": n,
            "share_of_rows": round(n / len(targets), 6),
            "unique_registrable_groups": len(g),
            "phishing_count": phish,
            "legitimate_count": legit,
            "phishing_prevalence": round(phish / n, 6) if n > 0 else None,
        }

    overlaps = {
        "train_val": len(group_sets["train"] & group_sets["val"]),
        "train_test": len(group_sets["train"] & group_sets["test"]),
        "val_test": len(group_sets["val"] & group_sets["test"]),
    }
    if any(v != 0 for v in overlaps.values()):
        raise RuntimeError(f"Group leakage detected across splits: {overlaps}")

    # Largest group concentration (anonymous, counts only).
    group_sizes = features_df["group_key"].value_counts()
    return {
        "method": "Deterministic stratified group-hash split (70/15/15) grouped by offline PSL registrable domain",
        "fold_allocation": {"train": "~70% of groups per stratum", "val": "~15% of groups per stratum", "test": "~15% of groups per stratum"},
        "random_seed": RANDOM_SEED,
        "grouping_key": "SHA-256 opaque hash of normalized registrable domain (or IP literal)",
        "psl_snapshot": psl_info,
        "total_rows": len(targets),
        "total_unique_groups": len(group_sizes),
        "max_rows_per_group": int(group_sizes.max()) if len(group_sizes) else 0,
        "groups_with_multiple_urls": int((group_sizes > 1).sum()),
        "splits": splits_out,
        "pairwise_group_overlap": overlaps,
        "zero_overlap_verified": True,
    }


def _classification_at_threshold(y_true: np.ndarray, scores: np.ndarray, threshold: float) -> dict[str, Any]:
    preds = scores >= threshold
    tp = int((preds & (y_true == 1)).sum())
    fp = int((preds & (y_true == 0)).sum())
    fn = int(((~preds) & (y_true == 1)).sum())
    tn = int(((~preds) & (y_true == 0)).sum())
    sel = tp + fp
    phish = tp + fn
    legit = fp + tn
    precision = round(tp / sel, 6) if sel > 0 else None
    recall = round(tp / phish, 6) if phish > 0 else None
    fpr = round(fp / legit, 6) if legit > 0 else None
    specificity = round(tn / legit, 6) if legit > 0 else None
    f1 = (
        round(2 * tp / (2 * tp + fp + fn), 6)
        if (2 * tp + fp + fn) > 0
        else None
    )
    return {
        "threshold": round(float(threshold), 6),
        "selected": sel,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "false_alarm_rate": fpr,
        "specificity": specificity,
    }


def _recall_at_capacity(
    y_true: np.ndarray,
    scores: np.ndarray,
    row_ids: np.ndarray,
    fractions: tuple[float, ...] = (0.01, 0.02, 0.05, 0.10, 0.20, 0.30, 0.50),
) -> list[dict[str, Any]]:
    n = len(y_true)
    total_phish = int(y_true.sum())
    total_legit = n - total_phish
    if n == 0:
        return []
    id_order = np.argsort(row_ids, kind="mergesort")
    id_rank = np.empty(n, dtype=np.int32)
    id_rank[id_order] = np.arange(n, dtype=np.int32)
    perm = np.lexsort((id_rank, -scores))
    y_sorted = y_true[perm]
    cum_tp = np.cumsum(y_sorted, dtype=np.int64)

    out: list[dict[str, Any]] = []
    for frac in fractions:
        k = max(1, min(n, round(n * frac)))
        tp = int(cum_tp[k - 1])
        fp = k - tp
        out.append(
            {
                "capacity_fraction": frac,
                "rank_k": k,
                "phishing_captured": tp,
                "legitimate_referred": fp,
                "precision": round(tp / k, 6),
                "recall": round(tp / total_phish, 6) if total_phish > 0 else None,
                "false_alarm_rate": round(fp / total_legit, 6) if total_legit > 0 else None,
            }
        )
    return out


def _select_validation_threshold(y_val: np.ndarray, val_scores: np.ndarray) -> float:
    """Select threshold maximizing F1 strictly on validation labels (never touches test)."""
    best_t = 0.50
    best_f1 = -1.0
    for candidate in np.linspace(0.05, 0.95, 91):
        preds = val_scores >= candidate
        score = float(f1_score(y_val, preds, zero_division=0))
        if score > best_f1:
            best_f1 = score
            best_t = float(candidate)
    return round(best_t, 4)


def _calibration_bins(y_true: np.ndarray, scores: np.ndarray, bins: int = 10) -> list[dict[str, Any]]:
    edges = np.linspace(0.0, 1.0, bins + 1)
    out: list[dict[str, Any]] = []
    for i in range(bins):
        lo, hi = float(edges[i]), float(edges[i + 1])
        if i == bins - 1:
            mask = (scores >= lo) & (scores <= hi)
        else:
            mask = (scores >= lo) & (scores < hi)
        count = int(mask.sum())
        out.append(
            {
                "bin_start": round(lo, 2),
                "bin_end": round(hi, 2),
                "count": count,
                "mean_predicted_score": round(float(scores[mask].mean()), 6) if count > 0 else None,
                "observed_phishing_rate": round(float(y_true[mask].mean()), 6) if count > 0 else None,
            }
        )
    return out


def _evaluate_split_metrics(
    y_true: np.ndarray,
    scores: np.ndarray,
    row_ids: np.ndarray,
    val_threshold: float,
) -> dict[str, Any]:
    """Compute ROC-free evaluation metrics (Average Precision, Brier, LogLoss, capture)."""
    clipped = np.clip(scores, 1e-6, 1.0 - 1e-6)
    has_both = len(np.unique(y_true)) == 2
    return {
        "rows": len(y_true),
        "phishing_count": int(y_true.sum()),
        "legitimate_count": int(len(y_true) - y_true.sum()),
        "average_precision": round(float(average_precision_score(y_true, scores)), 6) if has_both else None,
        "brier_score": round(float(brier_score_loss(y_true, scores)), 6),
        "log_loss": round(float(log_loss(y_true, clipped, labels=[0, 1])), 6),
        "at_default_threshold_0_50": _classification_at_threshold(y_true, scores, 0.50),
        "at_validation_f1_threshold": _classification_at_threshold(y_true, scores, val_threshold),
        "recall_at_capacity": _recall_at_capacity(y_true, scores, row_ids),
        "calibration_bins": _calibration_bins(y_true, scores, bins=10),
    }


def _build_logreg_pipeline() -> Pipeline:
    return Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            (
                "clf",
                LogisticRegression(
                    C=1.0,
                    solver="lbfgs",
                    max_iter=1000,
                    random_state=RANDOM_SEED,
                ),
            ),
        ]
    )


def _build_hist_gbdt() -> HistGradientBoostingClassifier:
    return HistGradientBoostingClassifier(
        max_iter=200,
        learning_rate=0.08,
        max_depth=6,
        min_samples_leaf=30,
        l2_regularization=1.0,
        early_stopping=True,
        validation_fraction=0.10,
        n_iter_no_change=15,
        random_state=RANDOM_SEED,
    )


def _build_eda(
    raw_df: pd.DataFrame,
    dedup_features: pd.DataFrame,
    targets: np.ndarray,
    normalized_urls: pd.Series,
    conflict_url_count: int,
    dropped_conflict_rows: int,
    duplicate_url_rows_dropped: int,
) -> dict[str, Any]:
    source_cols = list(raw_df.attrs.get("source_columns", []))
    raw_label_counts = raw_df["label"].value_counts().to_dict()
    analysis_df = dedup_features.copy()
    analysis_df["is_phishing"] = targets
    analysis_df["scheme_x_www"] = (
        analysis_df["scheme"].astype(str)
        + "__www="
        + analysis_df["has_www_prefix"].astype(int).astype(str)
    )

    # Quantiles for representative structural features by class (no raw URLs).
    dist_features = (
        "url_length",
        "host_length",
        "subdomain_count",
        "path_depth",
        "query_length",
        "digit_ratio",
        "special_ratio",
        "host_entropy",
        "url_entropy",
        "tld_length",
    )
    feature_distributions: dict[str, dict[str, dict[str, float]]] = {}
    for col in dist_features:
        feature_distributions[col] = {
            "phishing": _quantiles_dict(analysis_df.loc[analysis_df["is_phishing"] == 1, col]),
            "legitimate": _quantiles_dict(analysis_df.loc[analysis_df["is_phishing"] == 0, col]),
        }

    # Check exact collection-bias signal counts.
    https_www_mask = (analysis_df["scheme"] == "https") & (analysis_df["has_www_prefix"] == 1)
    http_legit = int(((analysis_df["scheme"] == "http") & (analysis_df["is_phishing"] == 0)).sum())
    no_www_legit = int(((analysis_df["has_www_prefix"] == 0) & (analysis_df["is_phishing"] == 0)).sum())
    total_legit = int((analysis_df["is_phishing"] == 0).sum())
    total_phish = int((analysis_df["is_phishing"] == 1).sum())

    return {
        "row_quality": {
            "raw_rows": len(raw_df),
            "raw_columns": len(source_cols),
            "missing_url_values": int(raw_df["URL"].isna().sum()),
            "missing_label_values": int(raw_df["label"].isna().sum()),
            "empty_url_strings": int((normalized_urls == "").sum()),
            "raw_exact_duplicate_url_rows": int(normalized_urls.duplicated().sum()),
            "unique_raw_urls": int(normalized_urls.nunique()),
            "conflicting_label_urls": int(conflict_url_count),
            "dropped_conflict_rows": int(dropped_conflict_rows),
            "dropped_duplicate_url_rows": int(duplicate_url_rows_dropped),
            "modeled_rows": len(analysis_df),
        },
        "class_balance": {
            "raw_source_labels": {
                "label_0_phishing": int(raw_label_counts.get(RAW_LABEL_PHISHING, 0)),
                "label_1_legitimate": int(raw_label_counts.get(RAW_LABEL_LEGITIMATE, 0)),
            },
            "modeled_dedup_labels": {
                "phishing": total_phish,
                "legitimate": total_legit,
                "phishing_prevalence": round(total_phish / len(analysis_df), 6),
            },
        },
        "feature_exclusions": {
            "excluded_source_columns": [c for c in source_cols if c not in ("URL", "label")],
            "note": EXCLUDED_SOURCE_COLUMNS_NOTE,
            "extracted_structural_feature_count": len(NUMERIC_FEATURE_COLUMNS),
        },
        "collection_bias_audit": {
            "summary": (
                f"In the deduplicated cohort, {http_legit} of {total_legit} legitimate URLs use http:// "
                f"and {no_www_legit} of {total_legit} legitimate URLs omit the www. prefix. "
                f"({int(https_www_mask.sum())} rows are https:// with www. prefix.) "
                "URL scheme and www prefix strongly separate the two collection sources and "
                "must be surfaced as a benchmark limitation rather than assumed to generalize."
            ),
            "by_scheme": _crosstab_summary(analysis_df, "scheme"),
            "by_scheme_and_www": _crosstab_summary(analysis_df, "scheme_x_www"),
            "by_host_kind": _crosstab_summary(analysis_df, "host_kind"),
            "by_length_band": _crosstab_summary(analysis_df, "length_band"),
            "by_subdomain_band": _crosstab_summary(analysis_df, "subdomain_band"),
            "by_path_depth_band": _crosstab_summary(analysis_df, "path_depth_band"),
        },
        "feature_distributions_by_class": feature_distributions,
        "temporal_coverage": {
            "has_observation_timestamps": False,
            "note": "UCI 967 contains no event dates; staffing calendar sets static review capacity.",
        },
    }


def _logreg_feature_coefficients(pipeline: Pipeline, feature_names: list[str]) -> list[dict[str, Any]]:
    clf: LogisticRegression = pipeline.named_steps["clf"]
    coefs = clf.coef_[0]
    rows = [
        {
            "feature": name,
            "standardized_coefficient": round(float(val), 6),
            "abs_coefficient": round(float(abs(val)), 6),
            "direction": "higher_phishing_risk" if val > 0 else "lower_phishing_risk",
        }
        for name, val in zip(feature_names, coefs)
    ]
    return sorted(rows, key=lambda r: r["abs_coefficient"], reverse=True)


def _validation_permutation_importance(
    model: Any,
    X_val: np.ndarray,
    y_val: np.ndarray,
    feature_names: list[str],
    sample_size: int = 8000,
) -> list[dict[str, Any]]:
    """Fast, bounded, validation-only AP-drop importance (test set never touched)."""
    rng = np.random.default_rng(RANDOM_SEED)
    if len(y_val) > sample_size:
        idx = rng.choice(len(y_val), size=sample_size, replace=False)
        X_sub = X_val[idx].copy()
        y_sub = y_val[idx]
    else:
        X_sub = X_val.copy()
        y_sub = y_val
    base_scores = model.predict_proba(X_sub)[:, 1]
    base_ap = float(average_precision_score(y_sub, base_scores))
    rows: list[dict[str, Any]] = []
    for col_idx, name in enumerate(feature_names):
        saved = X_sub[:, col_idx].copy()
        rng.shuffle(X_sub[:, col_idx])
        perm_ap = float(average_precision_score(y_sub, model.predict_proba(X_sub)[:, 1]))
        X_sub[:, col_idx] = saved
        rows.append(
            {
                "feature": name,
                "ap_drop": round(base_ap - perm_ap, 6),
            }
        )
    return sorted(rows, key=lambda r: r["ap_drop"], reverse=True)[:15]


def run_etl(
    *,
    mode: Literal["cold", "warm"] = "cold",
    refresh: bool = False,
    source_zip: Path = DEFAULT_SOURCE_ZIP,
    artifacts_dir: Path = DEFAULT_ARTIFACTS_DIR,
    model_cache_dir: Path = DEFAULT_MODEL_CACHE_DIR,
    expected_sha256: str | None = EXPECTED_ZIP_SHA256,
) -> dict[str, Any]:
    """Execute LinkSieve ETL, EDA, grouped split, model training, and artifact verification."""
    apply_bounded_thread_env(1)
    started = time.perf_counter()
    source_zip = Path(source_zip)
    artifacts_dir = Path(artifacts_dir)
    model_cache_dir = Path(model_cache_dir)
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    model_cache_dir.mkdir(parents=True, exist_ok=True)

    # In warm mode, reuse already-verified offline artifacts when refresh is not requested.
    if mode == "warm" and not refresh and (artifacts_dir / "manifest.json").exists():
        try:
            existing = load_evidence_bundle(artifacts_dir)
            if source_zip.exists() and expected_sha256:
                zip_sha = compute_sha256(source_zip)
                source_matches = zip_sha == existing.manifest["source"].get("zip_sha256")
            else:
                source_matches = True
            if source_matches:
                elapsed = round(time.perf_counter() - started, 3)
                return {
                    "mode": "warm",
                    "action": "reused_verified_artifacts",
                    "evidence_version": existing.evidence_version,
                    "test_rows": existing.row_count,
                    "elapsed_seconds": elapsed,
                }
        except EvidenceIntegrityError:
            pass

    acq = download_source_zip(
        SOURCE_ZIP_URL,
        source_zip,
        expected_sha256=expected_sha256,
        expected_csv_name=SOURCE_EXPECTED_CSV,
        timeout_seconds=60.0,
        max_retries=3,
        refresh=refresh,
    )
    zip_sha256 = str(acq["sha256"])
    csv_member = str(acq["csv_member"])
    psl_info = get_psl_snapshot_info()

    # Load raw URL and label columns only (all site/corpus/ID columns excluded).
    raw_df = _load_raw_dataframe(source_zip, csv_member)
    _validate_raw_labels(raw_df)

    norm_urls = raw_df["URL"].fillna("").astype(str).map(normalize_url_string)
    raw_target = (raw_df["label"].to_numpy(dtype=np.int8) == RAW_LABEL_PHISHING).astype(np.int8)

    # Detect and drop any conflicting-label URLs before deduplication.
    url_frame = pd.DataFrame({"_url": norm_urls, "is_phishing": raw_target})
    label_nunique = url_frame.groupby("_url", sort=False)["is_phishing"].nunique()
    conflicting_urls = set(label_nunique[label_nunique > 1].index.tolist())
    conflict_mask = url_frame["_url"].isin(conflicting_urls)
    dropped_conflict_rows = int(conflict_mask.sum())

    clean_frame = url_frame.loc[~conflict_mask].copy()
    before_dedup = len(clean_frame)
    clean_frame = clean_frame.drop_duplicates(subset=["_url"], keep="first").reset_index(drop=True)
    duplicate_url_rows_dropped = before_dedup - len(clean_frame)

    # Extract deterministic structural URL features and opaque group keys.
    features_df = extract_features_dataframe(clean_frame["_url"])
    # Free raw URL strings immediately after feature extraction.
    del clean_frame["_url"], url_frame

    # Check if two distinct raw strings ever collided on opaque row_id (astronomically unlikely).
    if not features_df["row_id"].is_unique:
        keep_mask = ~features_df["row_id"].duplicated(keep="first")
        features_df = features_df.loc[keep_mask].reset_index(drop=True)
        clean_frame = clean_frame.loc[keep_mask].reset_index(drop=True)

    targets = clean_frame["is_phishing"].to_numpy(dtype=np.int8)
    eda_payload = _build_eda(
        raw_df=raw_df,
        dedup_features=features_df,
        targets=targets,
        normalized_urls=norm_urls,
        conflict_url_count=len(conflicting_urls),
        dropped_conflict_rows=dropped_conflict_rows,
        duplicate_url_rows_dropped=duplicate_url_rows_dropped,
    )
    del raw_df, norm_urls

    # Grouped train / validation / test split with strictly zero registrable-domain overlap.
    split_labels = _assign_grouped_splits(
        features_df["group_key"].to_numpy(),
        targets,
        seed=RANDOM_SEED,
    )
    split_audit = _compute_split_audit(features_df, targets, split_labels, psl_info)

    feature_cols = list(NUMERIC_FEATURE_COLUMNS)
    X_all = features_df[feature_cols].to_numpy(dtype=np.float32)
    row_ids_all = features_df["row_id"].to_numpy(dtype=str)

    train_mask = split_labels == "train"
    val_mask = split_labels == "val"
    test_mask = split_labels == "test"

    X_train, y_train = X_all[train_mask], targets[train_mask]
    X_val, y_val = X_all[val_mask], targets[val_mask]
    X_test, y_test = X_all[test_mask], targets[test_mask]
    val_ids = row_ids_all[val_mask]
    test_ids = row_ids_all[test_mask]

    # Train both models (fixed settings, no hyperparameter search).
    logreg_model = _build_logreg_pipeline()
    logreg_model.fit(X_train, y_train)

    gbdt_model = _build_hist_gbdt()
    gbdt_model.fit(X_train, y_train)

    # Save local serialized estimators under gitignored data/cache/models/.
    joblib.dump(logreg_model, model_cache_dir / "logreg.joblib")
    joblib.dump(gbdt_model, model_cache_dir / "hist_gbdt.joblib")

    val_scores = {
        "logreg": logreg_model.predict_proba(X_val)[:, 1].astype(np.float64),
        "hist_gbdt": gbdt_model.predict_proba(X_val)[:, 1].astype(np.float64),
    }
    test_scores = {
        "logreg": logreg_model.predict_proba(X_test)[:, 1].astype(np.float64),
        "hist_gbdt": gbdt_model.predict_proba(X_test)[:, 1].astype(np.float64),
    }

    # Match the published replay precision, including ties, in every evaluation.
    test_scores = {name: np.round(values, 6) for name, values in test_scores.items()}
    # Threshold selection uses validation labels ONLY.
    val_thresholds = {
        m_id: _select_validation_threshold(y_val, val_scores[m_id]) for m_id in MODEL_IDS
    }

    # Collection-bias diagnostic slices on test (read-only reporting; test labels never tuned on).
    test_desc = features_df.loc[test_mask].reset_index(drop=True)
    https_mask = (test_desc["scheme"] == "https").to_numpy(dtype=bool)
    https_www_mask = https_mask & (test_desc["has_www_prefix"].to_numpy(dtype=int) == 1)

    # Diagnostic sensitivity ablation WITHOUT scheme_is_https, scheme_is_http, has_www_prefix.
    sens_cols = [c for c in feature_cols if c not in SENSITIVITY_DROPPED_FEATURES]
    sens_idx = [feature_cols.index(c) for c in sens_cols]
    sens_gbdt = _build_hist_gbdt()
    sens_gbdt.fit(X_train[:, sens_idx], y_train)
    sens_val_scores = sens_gbdt.predict_proba(X_val[:, sens_idx])[:, 1].astype(np.float64)
    sens_test_scores = sens_gbdt.predict_proba(X_test[:, sens_idx])[:, 1].astype(np.float64)
    sens_val_t = _select_validation_threshold(y_val, sens_val_scores)

    models_metrics: dict[str, Any] = {}
    for m_id in MODEL_IDS:
        entry: dict[str, Any] = {
            "model_id": m_id,
            "model_label": MODEL_LABELS[m_id],
            "validation_f1_threshold": val_thresholds[m_id],
            "validation": _evaluate_split_metrics(y_val, val_scores[m_id], val_ids, val_thresholds[m_id]),
            "test": _evaluate_split_metrics(y_test, test_scores[m_id], test_ids, val_thresholds[m_id]),
            "test_slices": {
                "https_only": _evaluate_split_metrics(
                    y_test[https_mask],
                    test_scores[m_id][https_mask],
                    test_ids[https_mask],
                    val_thresholds[m_id],
                ),
                "https_with_www_only": _evaluate_split_metrics(
                    y_test[https_www_mask],
                    test_scores[m_id][https_www_mask],
                    test_ids[https_www_mask],
                    val_thresholds[m_id],
                ),
            },
        }
        if m_id == "logreg":
            entry["hyperparameters"] = {"scaler": "StandardScaler", "C": 1.0, "solver": "lbfgs", "max_iter": 1000}
            entry["feature_coefficients"] = _logreg_feature_coefficients(logreg_model, feature_cols)
        else:
            entry["hyperparameters"] = {
                "max_iter": 200,
                "learning_rate": 0.08,
                "max_depth": 6,
                "min_samples_leaf": 30,
                "l2_regularization": 1.0,
                "early_stopping": True,
                "actual_iterations": int(gbdt_model.n_iter_),
            }
            entry["validation_permutation_importance_top15"] = _validation_permutation_importance(
                gbdt_model, X_val, y_val, feature_cols
            )
        models_metrics[m_id] = entry

    from link_sieve.stress import audit_template, matching_template

    test_desc["matched"] = matching_template(test_desc)
    metrics_payload = {
        "matched": audit_template(test_desc, y_test, test_scores),
        "evaluation_protocol": (
            "ROC-free evaluation using Average Precision (PR-AUC), Brier score, Log loss, "
            "Recall@capacity, and fixed-threshold classification counts. "
            "All test labels were held out of model fitting, threshold selection, and feature importance."
        ),
        "primary_metric": "average_precision",
        "models": models_metrics,
        "collection_bias_sensitivity_ablation": {
            "description": (
                "Diagnostic Histogram Gradient Boosting retrained without scheme_is_https, "
                "scheme_is_http, and has_www_prefix to quantify how strongly performance depends "
                "on URL-collection normalization differences."
            ),
            "dropped_features": list(SENSITIVITY_DROPPED_FEATURES),
            "remaining_feature_count": len(sens_cols),
            "validation": _evaluate_split_metrics(y_val, sens_val_scores, val_ids, sens_val_t),
            "test": _evaluate_split_metrics(y_test, sens_test_scores, test_ids, sens_val_t),
        },
    }

    # Build compact anonymous test evidence (NO raw URLs, NO domains, NO TLDs, NO group keys).
    evidence_df = pd.DataFrame(
        {
            "row_id": test_ids,
            "score_hist_gbdt": np.round(test_scores["hist_gbdt"], 6),
            "score_logreg": np.round(test_scores["logreg"], 6),
            "is_phishing": y_test.astype(np.int8),
        }
    )
    for col in DESCRIPTOR_COLUMNS:
        evidence_df[col] = test_desc[col].to_numpy()
    # Deterministic row order by row_id so rebuilds produce stable content digests.
    evidence_df = evidence_df.sort_values("row_id", kind="mergesort").reset_index(drop=True)

    evidence_path = artifacts_dir / "test_evidence.csv.gz"
    csv_bytes = evidence_df.to_csv(index=False, lineterminator="\n").encode("utf-8")
    import gzip

    gz_bytes = gzip.compress(csv_bytes, compresslevel=6, mtime=0)
    _atomic_write_bytes(evidence_path, gz_bytes)
    evidence_sha = hashlib.sha256(gz_bytes).hexdigest()

    eda_sha = _atomic_write_json(artifacts_dir / "eda.json", eda_payload)
    split_sha = _atomic_write_json(artifacts_dir / "split_audit.json", split_audit)
    metrics_sha = _atomic_write_json(artifacts_dir / "metrics.json", metrics_payload)

    artifact_hashes = {
        "eda.json": eda_sha,
        "split_audit.json": split_sha,
        "metrics.json": metrics_sha,
        "test_evidence.csv.gz": evidence_sha,
    }
    # Deterministic content-based evidence version so run_id is reproducible across rebuilds.
    version_seed = json.dumps(
        {
            "zip_sha256": zip_sha256,
            "artifact_hashes": artifact_hashes,
        },
        sort_keys=True,
        separators=(",", ":"),
    )
    evidence_version = f"ev_{hashlib.sha256(version_seed.encode('utf-8')).hexdigest()[:12]}"

    manifest = {
        "schema_version": "1.0.0",
        "evidence_version": evidence_version,
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "build_mode": mode,
        "source": {
            "name": SOURCE_NAME,
            "authors": SOURCE_AUTHORS,
            "page_url": SOURCE_PAGE_URL,
            "download_url": SOURCE_ZIP_URL,
            "license": SOURCE_LICENSE,
            "license_url": SOURCE_LICENSE_URL,
            "zip_filename": source_zip.name,
            "zip_sha256": zip_sha256,
            "csv_member": csv_member,
            "downloaded_this_run": bool(acq["downloaded"]),
            "has_observation_timestamps": False,
        },
        "label_mapping": {
            "raw_phishing": RAW_LABEL_PHISHING,
            "raw_legitimate": RAW_LABEL_LEGITIMATE,
            "modeled_positive_class": "is_phishing=1 (source label 0)",
            "modeled_negative_class": "is_phishing=0 (source label 1)",
            "description": LABEL_ORIENTATION_DESCRIPTION,
        },
        "grouping": {
            "method": "registrable_domain_offline_psl",
            "psl_snapshot": psl_info,
            "zero_overlap_verified": True,
        },
        "features": {
            "numeric_count": len(feature_cols),
            "numeric_features": feature_cols,
            "descriptors": list(DESCRIPTOR_COLUMNS),
            "excluded_note": EXCLUDED_SOURCE_COLUMNS_NOTE,
        },
        "environment": {
            "python": platform.python_version(),
            "scikit_learn": importlib.metadata.version("scikit-learn"),
            "pandas": importlib.metadata.version("pandas"),
            "numpy": importlib.metadata.version("numpy"),
            "tldextract": importlib.metadata.version("tldextract"),
            "random_seed": RANDOM_SEED,
        },
        "limitations": list(LIMITATIONS),
        "test_evidence_rows": len(evidence_df),
        "test_evidence_size_bytes": len(gz_bytes),
        "artifact_hashes": artifact_hashes,
    }
    _atomic_write_json(artifacts_dir / "manifest.json", manifest)

    elapsed = round(time.perf_counter() - started, 3)
    return {
        "mode": mode,
        "action": "rebuilt",
        "evidence_version": evidence_version,
        "zip_sha256": zip_sha256,
        "modeled_rows": len(targets),
        "test_rows": len(evidence_df),
        "test_evidence_size_bytes": len(gz_bytes),
        "hist_gbdt_test_ap": models_metrics["hist_gbdt"]["test"]["average_precision"],
        "logreg_test_ap": models_metrics["logreg"]["test"]["average_precision"],
        "elapsed_seconds": elapsed,
    }
