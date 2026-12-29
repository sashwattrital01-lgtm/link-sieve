"""Checksum-verified source acquisition with bounded retries, timeouts, and atomic writes."""

from __future__ import annotations

import hashlib
import os
import tempfile
import time
import zipfile
from pathlib import Path

import httpx


class SourceAcquisitionError(RuntimeError):
    """Raised when downloading or preparing the source archive fails."""


class ChecksumMismatchError(SourceAcquisitionError):
    """Raised when a downloaded or cached archive does not match its expected SHA-256."""


class ArchiveValidationError(SourceAcquisitionError):
    """Raised when the source ZIP is corrupt, missing the expected CSV, or unsafe."""


def compute_sha256(path: Path, chunk_size: int = 1024 * 1024) -> str:
    """Compute hex SHA-256 digest of a file."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def verify_file_checksum(path: Path, expected_sha256: str) -> str:
    """Verify a file matches expected SHA-256 (case-insensitive) and return the actual digest."""
    actual = compute_sha256(path)
    expected_norm = expected_sha256.strip().lower()
    if actual != expected_norm:
        raise ChecksumMismatchError(
            f"SHA-256 mismatch for {path.name}: expected {expected_norm}, got {actual}."
        )
    return actual


def validate_zip_archive(zip_path: Path, expected_csv_name: str | None = None) -> str:
    """Validate ZIP integrity and return the member name of the dataset CSV."""
    if not zip_path.exists():
        raise ArchiveValidationError(f"Source archive not found: {zip_path}")
    try:
        with zipfile.ZipFile(zip_path, "r") as zf:
            names = zf.namelist()
            if not names:
                raise ArchiveValidationError("Source ZIP archive is empty.")
            for name in names:
                member_path = Path(name)
                if member_path.is_absolute() or ".." in member_path.parts:
                    raise ArchiveValidationError(f"Unsafe archive member path rejected: {name}")
            csv_members = [n for n in names if n.lower().endswith(".csv")]
            if not csv_members:
                raise ArchiveValidationError("Source ZIP archive contains no CSV member.")
            if expected_csv_name:
                exact = [n for n in csv_members if Path(n).name == expected_csv_name]
                if not exact:
                    raise ArchiveValidationError(
                        f"Expected CSV '{expected_csv_name}' not found in archive; "
                        f"found {[Path(n).name for n in csv_members]}."
                    )
                selected = exact[0]
            else:
                selected = csv_members[0]
            # Verify CRC integrity of the selected CSV member only.
            bad_member = zf.testzip()
            if bad_member is not None:
                raise ArchiveValidationError(f"Corrupt ZIP member detected: {bad_member}")
            return selected
    except zipfile.BadZipFile as exc:
        raise ArchiveValidationError(f"Invalid ZIP archive {zip_path.name}: {exc}") from exc


def download_source_zip(
    url: str,
    dest_path: Path,
    *,
    expected_sha256: str | None = None,
    expected_csv_name: str | None = None,
    timeout_seconds: float = 30.0,
    max_retries: int = 3,
    backoff_seconds: float = 1.5,
    refresh: bool = False,
    transport: httpx.BaseTransport | None = None,
) -> dict[str, object]:
    """Download and verify the source ZIP with bounded retries and atomic replacement.

    Returns a dictionary containing `path`, `sha256`, `size_bytes`, `csv_member`, and `downloaded`.
    """
    if max_retries < 1:
        raise ValueError("max_retries must be >= 1")
    if timeout_seconds <= 0:
        raise ValueError("timeout_seconds must be > 0")

    dest_path = Path(dest_path)
    dest_path.parent.mkdir(parents=True, exist_ok=True)

    # Reuse verified local archive when refresh is False.
    if dest_path.exists() and not refresh:
        csv_member = validate_zip_archive(dest_path, expected_csv_name)
        actual_sha = (
            verify_file_checksum(dest_path, expected_sha256)
            if expected_sha256
            else compute_sha256(dest_path)
        )
        return {
            "path": dest_path,
            "sha256": actual_sha,
            "size_bytes": dest_path.stat().st_size,
            "csv_member": csv_member,
            "downloaded": False,
        }

    last_error: Exception | None = None
    timeout = httpx.Timeout(timeout_seconds, connect=min(timeout_seconds, 15.0))

    for attempt in range(1, max_retries + 1):
        fd, tmp_name = tempfile.mkstemp(
            prefix=f".{dest_path.name}.",
            suffix=".tmp",
            dir=str(dest_path.parent),
        )
        tmp_path = Path(tmp_name)
        try:
            digest = hashlib.sha256()
            size_bytes = 0
            with os.fdopen(fd, "wb") as out_file:
                with httpx.Client(
                    timeout=timeout,
                    follow_redirects=True,
                    transport=transport,
                    headers={"User-Agent": "LinkSieve-Research-ETL/0.1"},
                ) as client, client.stream("GET", url) as response:
                    response.raise_for_status()
                    for chunk in response.iter_bytes(chunk_size=65536):
                        out_file.write(chunk)
                        digest.update(chunk)
                        size_bytes += len(chunk)
                out_file.flush()
                os.fsync(out_file.fileno())

            actual_sha = digest.hexdigest()
            if expected_sha256 and actual_sha != expected_sha256.strip().lower():
                raise ChecksumMismatchError(
                    f"SHA-256 mismatch after download from {url}: "
                    f"expected {expected_sha256.strip().lower()}, got {actual_sha}."
                )

            csv_member = validate_zip_archive(tmp_path, expected_csv_name)
            os.replace(tmp_path, dest_path)
            return {
                "path": dest_path,
                "sha256": actual_sha,
                "size_bytes": size_bytes,
                "csv_member": csv_member,
                "downloaded": True,
            }
        except (ChecksumMismatchError, ArchiveValidationError):
            tmp_path.unlink(missing_ok=True)
            raise
        except (httpx.HTTPError, OSError) as exc:
            tmp_path.unlink(missing_ok=True)
            last_error = exc
            if attempt < max_retries:
                time.sleep(backoff_seconds * attempt)
        except Exception:
            tmp_path.unlink(missing_ok=True)
            raise

    raise SourceAcquisitionError(
        f"Failed to download source archive after {max_retries} attempt(s): {last_error}"
    ) from last_error
