"""Offline tests for source acquisition safeguards and deterministic URL features."""

from __future__ import annotations

import hashlib
import io
import zipfile
from pathlib import Path

import httpx
import pytest

from link_sieve.acquire import (
    ArchiveValidationError,
    ChecksumMismatchError,
    SourceAcquisitionError,
    download_source_zip,
)
from link_sieve.features import (
    extract_single_url_record,
    get_offline_extractor,
    get_psl_snapshot_info,
)


def _make_zip_bytes(member_name: str = "sample.csv", content: bytes = b"URL,label\n") -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr(member_name, content)
    return buf.getvalue()


def test_download_verifies_checksum_and_reuses_cache(tmp_path: Path) -> None:
    payload = _make_zip_bytes("PhiUSIIL_Phishing_URL_Dataset.csv", b"URL,label\nhttps://example.test,1\n")
    expected_sha = hashlib.sha256(payload).hexdigest()
    calls = {"count": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["count"] += 1
        return httpx.Response(200, content=payload)

    dest = tmp_path / "dataset.zip"
    transport = httpx.MockTransport(handler)
    first = download_source_zip(
        "https://offline.test/dataset.zip",
        dest,
        expected_sha256=expected_sha,
        expected_csv_name="PhiUSIIL_Phishing_URL_Dataset.csv",
        transport=transport,
    )
    assert first["downloaded"] is True
    assert first["sha256"] == expected_sha
    assert calls["count"] == 1
    assert dest.exists()
    assert not list(tmp_path.glob("*.tmp"))

    # Second call reuses verified cached archive without hitting transport.
    second = download_source_zip(
        "https://offline.test/dataset.zip",
        dest,
        expected_sha256=expected_sha,
        expected_csv_name="PhiUSIIL_Phishing_URL_Dataset.csv",
        transport=transport,
    )
    assert second["downloaded"] is False
    assert calls["count"] == 1


def test_download_checksum_mismatch_raises_and_cleans_tmp(tmp_path: Path) -> None:
    payload = _make_zip_bytes("data.csv", b"URL,label\n")
    dest = tmp_path / "bad.zip"
    transport = httpx.MockTransport(lambda req: httpx.Response(200, content=payload))

    with pytest.raises(ChecksumMismatchError):
        download_source_zip(
            "https://offline.test/bad.zip",
            dest,
            expected_sha256="0" * 64,
            expected_csv_name="data.csv",
            transport=transport,
        )
    assert not dest.exists()
    assert not list(tmp_path.glob("*.tmp"))


def test_download_bounded_retries_and_failure(tmp_path: Path) -> None:
    calls = {"count": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["count"] += 1
        return httpx.Response(503, content=b"unavailable")

    dest = tmp_path / "retry.zip"
    with pytest.raises(SourceAcquisitionError):
        download_source_zip(
            "https://offline.test/retry.zip",
            dest,
            max_retries=2,
            backoff_seconds=0.0,
            transport=httpx.MockTransport(handler),
        )
    assert calls["count"] == 2
    assert not dest.exists()


def test_download_rejects_traversal_and_missing_csv(tmp_path: Path) -> None:
    traversal_zip = _make_zip_bytes("../evil.csv", b"x")
    dest = tmp_path / "trav.zip"
    with pytest.raises(ArchiveValidationError, match="Unsafe archive member"):
        download_source_zip(
            "https://offline.test/trav.zip",
            dest,
            transport=httpx.MockTransport(lambda req: httpx.Response(200, content=traversal_zip)),
        )

    wrong_csv_zip = _make_zip_bytes("other.csv", b"URL,label\n")
    with pytest.raises(ArchiveValidationError, match="Expected CSV"):
        download_source_zip(
            "https://offline.test/wrong.zip",
            tmp_path / "wrong.zip",
            expected_csv_name="expected.csv",
            transport=httpx.MockTransport(lambda req: httpx.Response(200, content=wrong_csv_zip)),
        )


def test_offline_psl_snapshot_and_registrable_grouping() -> None:
    extractor = get_offline_extractor()
    assert extractor.suffix_list_urls == ()
    snap = get_psl_snapshot_info()
    assert snap["mode"] == "offline_bundled_snapshot_no_network"
    assert len(snap["snapshot_sha256"]) == 64

    a = extract_single_url_record("https://login.portal.example.co.uk/auth?next=%2Fhome")
    b = extract_single_url_record("http://www.example.co.uk/")
    c = extract_single_url_record("https://different-site.org/path")

    # Same registrable domain under multi-part public suffix shares identical opaque group_key.
    assert a["group_key"] == b["group_key"]
    assert a["group_key"] != c["group_key"]
    assert a["row_id"] != b["row_id"]

    # Ensure zero raw domain or URL text leaks into extracted records.
    joined = " ".join(str(v) for v in a.values()).lower()
    assert "example" not in joined
    assert "co.uk" not in joined
    assert "http://" not in joined
    assert "https://" not in joined


def test_structural_features_handle_edge_cases() -> None:
    ipv4 = extract_single_url_record("http://192.168.1.10:8080/login.php?id=1&u=2")
    assert ipv4["host_is_ip"] == 1
    assert ipv4["host_is_ipv6"] == 0
    assert ipv4["host_kind"] == "ip"
    assert ipv4["has_explicit_port"] == 1
    assert ipv4["has_suspicious_extension"] == 1
    assert ipv4["query_param_count"] == 2

    ipv6 = extract_single_url_record("https://[2001:db8::1]/a//b")
    assert ipv6["host_is_ip"] == 1
    assert ipv6["host_is_ipv6"] == 1
    assert ipv6["has_double_slash_in_path"] == 1

    puny = extract_single_url_record("https://xn--exmple-cua.test/user@host%20name")
    assert puny["host_is_punycode"] == 1
    assert puny["has_at_symbol"] == 1
    assert puny["has_encoded_chars"] == 1

    empty = extract_single_url_record("")
    assert empty["url_length"] == 0
    assert empty["host_kind"] == "other"
