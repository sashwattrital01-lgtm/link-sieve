"""Shared configuration, constants, and provenance metadata for LinkSieve."""

from __future__ import annotations

import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_RAW_DIR = PROJECT_ROOT / "data" / "raw"
DATA_CACHE_DIR = PROJECT_ROOT / "data" / "cache"
DEFAULT_SOURCE_ZIP = DATA_RAW_DIR / "phiusiil_phishing_url_dataset.zip"
DEFAULT_MODEL_CACHE_DIR = DATA_CACHE_DIR / "models"
DEFAULT_ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"

SOURCE_NAME = "PhiUSIIL Phishing URL Dataset (UCI ML Repository #967)"
SOURCE_AUTHORS = "Arvind Prasad and Shalini Chandra"
SOURCE_PAGE_URL = "https://archive.ics.uci.edu/dataset/967/phiusiil+phishing+url+website"
SOURCE_ZIP_URL = (
    "https://archive.ics.uci.edu/static/public/967/phiusiil+phishing+url+dataset.zip"
)
SOURCE_LICENSE = "CC BY 4.0"
SOURCE_LICENSE_URL = "https://creativecommons.org/licenses/by/4.0/"
SOURCE_EXPECTED_CSV = "PhiUSIIL_Phishing_URL_Dataset.csv"
# Verified SHA-256 of the UCI 967 PhiUSIIL archive (can be overridden via CLI/env).
EXPECTED_ZIP_SHA256: str | None = (
    "0a639fd03aea6308c5b1c10c92aa23c2ce1505447a9137271865cd0badc9a59a"
)

# Explicit label mapping per contract: source label 0 is phishing (positive class = 1).
RAW_LABEL_PHISHING = 0
RAW_LABEL_LEGITIMATE = 1
LABEL_ORIENTATION_DESCRIPTION = (
    "Source label 0 = phishing (modeled positive class is_phishing=1); "
    "source label 1 = legitimate (modeled negative class is_phishing=0)."
)

# Deterministic split and modeling settings (no hyperparameter search).
RANDOM_SEED = 42
TRAIN_FRACTION = 0.70
VAL_FRACTION = 0.15
TEST_FRACTION = 0.15

# Default scenario settings (calendar defines staffing capacity on an undated static cohort).
DEFAULT_START_DATE = "2026-01-05"
DEFAULT_END_DATE = "2026-01-11"
DEFAULT_DAILY_SLOTS = 500
DEFAULT_THRESHOLD = 0.50
DEFAULT_RANKER = "hist_gbdt"
MAX_DATE_SPAN_DAYS = 3660
MAX_DAILY_SLOTS = 100_000
MAX_QUEUE_LIMIT = 500
DEFAULT_QUEUE_LIMIT = 50

MODEL_IDS = ("hist_gbdt", "logreg")
MODEL_LABELS: dict[str, str] = {
    "hist_gbdt": "Histogram Gradient Boosting",
    "logreg": "Logistic Regression",
}

# Structural feature columns extracted solely from the URL string (no corpus/site/domain identity).
NUMERIC_FEATURE_COLUMNS: tuple[str, ...] = (
    "url_length",
    "scheme_is_https",
    "scheme_is_http",
    "has_explicit_port",
    "host_length",
    "host_is_ip",
    "host_is_ipv6",
    "host_is_punycode",
    "has_www_prefix",
    "subdomain_count",
    "subdomain_length",
    "domain_label_length",
    "tld_length",
    "path_length",
    "path_depth",
    "query_length",
    "query_param_count",
    "fragment_length",
    "digit_count",
    "letter_count",
    "special_char_count",
    "digit_ratio",
    "special_ratio",
    "uppercase_ratio",
    "dot_count",
    "hyphen_count",
    "underscore_count",
    "slash_count",
    "question_count",
    "ampersand_count",
    "equal_count",
    "percent_count",
    "at_count",
    "tilde_count",
    "colon_count",
    "semicolon_count",
    "has_at_symbol",
    "has_double_slash_in_path",
    "has_encoded_chars",
    "has_ip_in_path_or_query",
    "has_suspicious_extension",
    "max_token_length",
    "host_entropy",
    "url_entropy",
    "host_digit_ratio",
    "host_hyphen_count",
    "host_dot_count",
    "label_has_digits",
    "is_long_url",
)

# Anonymous categorical/boolean descriptors retained on test evidence for scenario filtering.
DESCRIPTOR_COLUMNS: tuple[str, ...] = (
    "matched",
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
)

FILTER_OPTIONS: dict[str, tuple[str, ...]] = {
    "scheme": ("https", "http", "other"),
    "host_kind": ("domain", "ip", "other"),
    "length_band": ("short", "medium", "long", "very_long"),
    "subdomain_band": ("none", "single", "multi"),
    "path_depth_band": ("root", "shallow", "deep"),
}

# Fixed salt for opaque identifier hashing (prevents casual reversal without leaking raw URLs).
OPAQUE_ID_NAMESPACE = "link-sieve:v1:opaque:"

LIMITATIONS: tuple[str, ...] = (
    (
        "The UCI 967 dataset has no observation timestamps; the planning date range multiplies "
        "inclusive days by daily review slots on a fixed static cohort rather than simulating arrivals."
    ),
    (
        "Never label an unreviewed link safe: unselected items are either below the chosen score "
        "threshold or deferred by review capacity."
    ),
    (
        "Features are derived solely from URL string structure; site contents, corpus similarity "
        "indices, domain reputation, and domain identity are intentionally excluded."
    ),
    (
        "PhiUSIIL exhibits substantial collection bias across URL scheme (http vs https), www prefix, "
        "and length distributions between phishing and legitimate sources; see EDA collection bias tables."
    ),
    "Historical research benchmark only: no URL visits, active scans, inbox hooks, or blocking.",
    "Raw URLs, registrable domains, and TLDs are never stored in published artifacts or served by the API.",
)


def apply_bounded_thread_env(max_threads: int = 1) -> None:
    """Bound BLAS/OpenMP thread pools for reproducible, low-overhead cold rebuilds."""
    value = str(max(1, int(max_threads)))
    for key in (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    ):
        os.environ.setdefault(key, value)
