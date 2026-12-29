"""Deterministic structural URL features and offline public suffix grouping.

Never visits URLs, performs DNS lookups, or emits raw URL/domain strings into derived outputs.
"""

from __future__ import annotations

import hashlib
import importlib.metadata
import ipaddress
import math
import re
from functools import lru_cache
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import numpy as np
import pandas as pd
import tldextract

from link_sieve.config import NUMERIC_FEATURE_COLUMNS, OPAQUE_ID_NAMESPACE

# Suspicious extensions checked purely as a boolean structural indicator on the URL path.
_SUSPICIOUS_EXTENSIONS = (
    ".exe",
    ".zip",
    ".scr",
    ".bat",
    ".cmd",
    ".msi",
    ".apk",
    ".php",
    ".js",
    ".jar",
    ".vbs",
    ".ps1",
    ".rar",
    ".7z",
)
_IP_IN_TEXT_RE = re.compile(r"(?:\d{1,3}\.){3}\d{1,3}")
_ENCODED_CHAR_RE = re.compile(r"%[0-9a-fA-F]{2}")
_TOKEN_SPLIT_RE = re.compile(r"[^a-zA-Z0-9]+")
_SCHEME_RE = re.compile(r"^[a-zA-Z][a-zA-Z0-9+.\-]*://")
_SPECIAL_CHAR_RE = re.compile(r"[^a-zA-Z0-9]")

# Singleton strictly-offline extractor backed by tldextract's bundled public suffix snapshot.
_OFFLINE_EXTRACTOR: tldextract.TLDExtract | None = None


def get_offline_extractor() -> tldextract.TLDExtract:
    """Return a strictly offline TLDExtract instance using the bundled PSL snapshot."""
    global _OFFLINE_EXTRACTOR
    if _OFFLINE_EXTRACTOR is None:
        _OFFLINE_EXTRACTOR = tldextract.TLDExtract(
            suffix_list_urls=(),
            cache_dir=False,
            fallback_to_snapshot=True,
        )
    return _OFFLINE_EXTRACTOR


def get_psl_snapshot_info() -> dict[str, str]:
    """Return version and integrity hash of the bundled offline public suffix snapshot."""
    pkg_dir = Path(tldextract.__file__).resolve().parent
    snapshot_path = pkg_dir / ".tld_set_snapshot"
    snapshot_sha256 = "unavailable"
    if snapshot_path.exists():
        snapshot_sha256 = hashlib.sha256(snapshot_path.read_bytes()).hexdigest()
    return {
        "library": "tldextract",
        "version": importlib.metadata.version("tldextract"),
        "mode": "offline_bundled_snapshot_no_network",
        "snapshot_file": snapshot_path.name,
        "snapshot_sha256": snapshot_sha256,
    }


def opaque_hash(value: str, prefix: str = "ls_", hex_len: int = 16) -> str:
    """Compute a deterministic opaque identifier without exposing the source string."""
    digest = hashlib.sha256(f"{OPAQUE_ID_NAMESPACE}{value}".encode("utf-8", errors="replace"))
    return f"{prefix}{digest.hexdigest()[:hex_len]}"


def normalize_url_string(raw_url: str) -> str:
    """Canonicalize whitespace for duplicate detection without altering semantics."""
    return raw_url.strip()


@lru_cache(maxsize=65536)
def _cached_extract_host(host: str) -> tuple[str, str, str]:
    """Cache offline PSL extraction per unique host string."""
    ext = get_offline_extractor()(host)
    return ext.subdomain or "", ext.domain or "", ext.suffix or ""


def _shannon_entropy(text: str) -> float:
    if not text:
        return 0.0
    length = len(text)
    counts: dict[str, int] = {}
    for ch in text:
        counts[ch] = counts.get(ch, 0) + 1
    inv_len = 1.0 / length
    return -sum((c * inv_len) * math.log2(c * inv_len) for c in counts.values())


def _is_ip_address(host: str) -> tuple[bool, bool]:
    """Return (is_ip, is_ipv6) for a bracket-stripped host string."""
    if not host:
        return False, False
    cleaned = host.strip("[]")
    try:
        ip = ipaddress.ip_address(cleaned)
        return True, isinstance(ip, ipaddress.IPv6Address)
    except ValueError:
        return False, False


def _band_length(url_length: int) -> str:
    if url_length < 30:
        return "short"
    if url_length < 60:
        return "medium"
    if url_length < 100:
        return "long"
    return "very_long"


def _band_subdomain(subdomain_count: int) -> str:
    if subdomain_count <= 0:
        return "none"
    if subdomain_count == 1:
        return "single"
    return "multi"


def _band_path_depth(path_depth: int) -> str:
    if path_depth <= 0:
        return "root"
    if path_depth <= 2:
        return "shallow"
    return "deep"


def extract_single_url_record(raw_url: str) -> dict[str, Any]:
    """Extract deterministic structural features, descriptors, and opaque group key for one URL.

    No raw URL, host, registrable domain, or TLD string is included in the returned dictionary.
    """
    text = normalize_url_string(str(raw_url)) if raw_url is not None else ""
    url_len = len(text)

    has_scheme = bool(_SCHEME_RE.match(text))
    parse_target = text if has_scheme else f"http://{text}" if text else "http://"
    try:
        parts = urlsplit(parse_target)
        raw_scheme = text.split("://", 1)[0].lower() if has_scheme else ""
        host = (parts.hostname or "").lower()
        path = parts.path or ""
        query = parts.query or ""
        fragment = parts.fragment or ""
        try:
            has_explicit_port = parts.port is not None
        except ValueError:
            # Malformed port counts as explicit port indicator without crashing.
            has_explicit_port = True
    except ValueError:
        raw_scheme = ""
        host = ""
        path = ""
        query = ""
        fragment = ""
        has_explicit_port = False

    if raw_scheme == "https":
        scheme = "https"
        scheme_is_https = 1
        scheme_is_http = 0
    elif raw_scheme == "http":
        scheme = "http"
        scheme_is_https = 0
        scheme_is_http = 1
    else:
        scheme = "other"
        scheme_is_https = 0
        scheme_is_http = 0

    host_is_ip, host_is_ipv6 = _is_ip_address(host)

    if host_is_ip:
        registrable_key = f"ip:{ipaddress.ip_address(host.strip('[]')).compressed}"
        host_kind = "ip"
        subdomain = ""
        domain_label = ""
        suffix = ""
    elif host:
        subdomain, domain_label, suffix = _cached_extract_host(host)
        if domain_label and suffix:
            registrable_key = f"reg:{domain_label}.{suffix}".lower()
            host_kind = "domain"
        elif domain_label or suffix:
            registrable_key = f"host:{host}"
            host_kind = "domain"
        else:
            registrable_key = f"host:{host}"
            host_kind = "other"
            domain_label = host
    else:
        registrable_key = f"empty:{opaque_hash(text, prefix='', hex_len=16)}"
        host_kind = "other"
        subdomain = ""
        domain_label = ""
        suffix = ""

    sub_labels = [lbl for lbl in subdomain.split(".") if lbl]
    subdomain_count = len(sub_labels)
    has_www_prefix = int(bool(sub_labels and sub_labels[0] == "www") or host.startswith("www."))
    host_is_punycode = int("xn--" in host)

    path_segments = [seg for seg in path.split("/") if seg]
    path_depth = len(path_segments)
    query_param_count = len([p for p in query.split("&") if p]) if query else 0

    digit_count = sum(ch.isdigit() for ch in text)
    letter_count = sum(ch.isalpha() for ch in text)
    upper_count = sum(ch.isupper() for ch in text)
    special_char_count = len(_SPECIAL_CHAR_RE.findall(text))
    denom = max(url_len, 1)
    host_denom = max(len(host), 1)
    host_digits = sum(ch.isdigit() for ch in host)

    tokens = _TOKEN_SPLIT_RE.split(text)
    max_token_length = max((len(t) for t in tokens), default=0)

    path_lower = path.lower()
    has_suspicious_extension = int(any(path_lower.endswith(e) for e in _SUSPICIOUS_EXTENSIONS))
    has_ip_in_path_or_query = int(bool(_IP_IN_TEXT_RE.search(f"{path}?{query}")))
    has_encoded_chars = int(bool(_ENCODED_CHAR_RE.search(text)))
    at_count = text.count("@")
    has_at_symbol = int(at_count > 0)
    has_double_slash_in_path = int("//" in path)
    digit_ratio = round(digit_count / denom, 6)

    record: dict[str, Any] = {
        # Opaque keys only — never raw URLs or domain names.
        "row_id": opaque_hash(text, prefix="ls_", hex_len=16),
        "group_key": opaque_hash(registrable_key, prefix="grp_", hex_len=16),
        # Numeric structural features (49 features).
        "url_length": url_len,
        "scheme_is_https": scheme_is_https,
        "scheme_is_http": scheme_is_http,
        "has_explicit_port": int(has_explicit_port),
        "host_length": len(host),
        "host_is_ip": int(host_is_ip),
        "host_is_ipv6": int(host_is_ipv6),
        "host_is_punycode": host_is_punycode,
        "has_www_prefix": has_www_prefix,
        "subdomain_count": subdomain_count,
        "subdomain_length": len(subdomain),
        "domain_label_length": len(domain_label),
        "tld_length": len(suffix),
        "path_length": len(path),
        "path_depth": path_depth,
        "query_length": len(query),
        "query_param_count": query_param_count,
        "fragment_length": len(fragment),
        "digit_count": digit_count,
        "letter_count": letter_count,
        "special_char_count": special_char_count,
        "digit_ratio": digit_ratio,
        "special_ratio": round(special_char_count / denom, 6),
        "uppercase_ratio": round(upper_count / denom, 6),
        "dot_count": text.count("."),
        "hyphen_count": text.count("-"),
        "underscore_count": text.count("_"),
        "slash_count": text.count("/"),
        "question_count": text.count("?"),
        "ampersand_count": text.count("&"),
        "equal_count": text.count("="),
        "percent_count": text.count("%"),
        "at_count": at_count,
        "tilde_count": text.count("~"),
        "colon_count": text.count(":"),
        "semicolon_count": text.count(";"),
        "has_at_symbol": has_at_symbol,
        "has_double_slash_in_path": has_double_slash_in_path,
        "has_encoded_chars": has_encoded_chars,
        "has_ip_in_path_or_query": has_ip_in_path_or_query,
        "has_suspicious_extension": has_suspicious_extension,
        "max_token_length": max_token_length,
        "host_entropy": round(_shannon_entropy(host), 6),
        "url_entropy": round(_shannon_entropy(text), 6),
        "host_digit_ratio": round(host_digits / host_denom, 6),
        "host_hyphen_count": host.count("-"),
        "host_dot_count": host.count("."),
        "label_has_digits": int(any(ch.isdigit() for ch in domain_label)),
        "is_long_url": int(url_len >= 60),
        # Anonymous categorical/boolean descriptors for scenario slicing & EDA.
        "scheme": scheme,
        "host_kind": host_kind,
        "length_band": _band_length(url_len),
        "subdomain_band": _band_subdomain(subdomain_count),
        "path_depth_band": _band_path_depth(path_depth),
        "has_query": bool(query),
        "has_digits_in_host": bool(host_digits > 0),
    }
    return record


def extract_features_dataframe(urls: pd.Series) -> pd.DataFrame:
    """Extract structural features and opaque group keys for a pandas Series of URL strings."""
    records = [extract_single_url_record(val) for val in urls.fillna("").astype(str).tolist()]
    frame = pd.DataFrame.from_records(records)
    # Enforce compact numeric dtypes.
    float_cols = {"digit_ratio", "special_ratio", "uppercase_ratio", "host_entropy", "url_entropy", "host_digit_ratio"}
    for col in NUMERIC_FEATURE_COLUMNS:
        if col in float_cols:
            frame[col] = frame[col].astype(np.float32)
        else:
            frame[col] = frame[col].astype(np.int32)
    return frame
