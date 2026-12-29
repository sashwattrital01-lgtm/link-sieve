"""Command-line interface for LinkSieve ETL, verification, and API server."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from link_sieve.config import (
    DEFAULT_ARTIFACTS_DIR,
    DEFAULT_MODEL_CACHE_DIR,
    DEFAULT_SOURCE_ZIP,
    EXPECTED_ZIP_SHA256,
    apply_bounded_thread_env,
)
from link_sieve.evidence import load_evidence_bundle


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="link-sieve",
        description="LinkSieve offline URL review-capacity ETL and API service.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    build_cmd = sub.add_parser("build", help="Rebuild derived evidence artifacts from UCI 967 ZIP.")
    build_cmd.add_argument(
        "--mode",
        choices=("cold", "warm"),
        default="cold",
        help="cold: rebuild split/models/artifacts from ZIP; warm: reuse verified cache if valid.",
    )
    build_cmd.add_argument(
        "--refresh",
        action="store_true",
        help="Force re-downloading the source ZIP with checksum verification and atomic replace.",
    )
    build_cmd.add_argument("--source-zip", type=Path, default=DEFAULT_SOURCE_ZIP)
    build_cmd.add_argument("--artifacts-dir", type=Path, default=DEFAULT_ARTIFACTS_DIR)
    build_cmd.add_argument("--model-cache-dir", type=Path, default=DEFAULT_MODEL_CACHE_DIR)
    build_cmd.add_argument("--expected-sha256", type=str, default=EXPECTED_ZIP_SHA256)
    build_cmd.add_argument("--max-threads", type=int, default=1)

    verify_cmd = sub.add_parser("verify", help="Verify offline artifacts manifest and checksums.")
    verify_cmd.add_argument("--artifacts-dir", type=Path, default=DEFAULT_ARTIFACTS_DIR)

    serve_cmd = sub.add_parser("serve", help="Run the FastAPI service.")
    serve_cmd.add_argument("--host", default="127.0.0.1")
    serve_cmd.add_argument("--port", type=int, default=8000)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    if args.command == "build":
        apply_bounded_thread_env(args.max_threads)
        from link_sieve.etl import run_etl

        summary = run_etl(
            mode=args.mode,
            refresh=args.refresh,
            source_zip=args.source_zip,
            artifacts_dir=args.artifacts_dir,
            model_cache_dir=args.model_cache_dir,
            expected_sha256=args.expected_sha256,
        )
        print(json.dumps(summary, indent=2))
        return 0

    if args.command == "verify":
        bundle = load_evidence_bundle(args.artifacts_dir)
        print(
            json.dumps(
                {
                    "status": "verified",
                    "evidence_version": bundle.evidence_version,
                    "test_rows": bundle.row_count,
                    "phishing_rows": bundle.phishing_count,
                    "legitimate_rows": bundle.legitimate_count,
                },
                indent=2,
            )
        )
        return 0

    if args.command == "serve":
        import uvicorn

        uvicorn.run("link_sieve.api:app", host=args.host, port=args.port, reload=False)
        return 0

    return 1


if __name__ == "__main__":
    sys.exit(main())
