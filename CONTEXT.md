# LinkSieve · implementation brief

## Lead acceptance and extension

The lead verified the baseline, added inverse target planning and introduced a stricter cohort. The original handoff below records the first build. The extended release is `ev_4136eb3b8fe4`. Use `GET /api/plan?matched=true&target=75&ranker=logreg&threshold=0&daily_slots=100`. The response includes the scenario and each ranker's minimum daily capacity, tie sensitivity, and marginal yield. The optional matched filter applies across endpoints. The metrics response includes 400 paired domain resamples on the matched cohort. Two independent cold builds matched the derived evidence version. Ten independent queue replays and 19 automated tests passed at this checkpoint.

**Decision.** A security operations lead has limited review capacity. Compare two ways to rank a fixed set of links, measure how many phishing cases reach review and inspect the trade-off in legitimate referrals. Historical research only. No site visits, inbox integration, active scans or automatic link blocking.

## Phase ownership

Read this file and ARCHITECTURE.md before contributing. One writer per branch. The analytics specialist owns Python packaging, ETL, EDA, model validation, FastAPI and backend tests on feat/analytics. Include a compact evidence bundle for a fresh offline launch. Record actual source, modules, commands, schema, endpoints, verification and limitations below. The lead verifies the 50% gate before building web/, report experience, Docker, documentation and CI on feat/ui. Read-only contributors return notes to the lead.

## Evidence

Use the [PhiUSIIL dataset](https://archive.ics.uci.edu/dataset/967/phiusiil+phishing+url+website) by Prasad and Chandra, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The ZIP is https://archive.ics.uci.edu/static/public/967/phiusiil+phishing+url+dataset.zip . Never visit URLs inside the data. Interpret source label 0 as phishing and 1 as legitimate. Analyze duplicates, conflicts, quality, imbalance, feature distributions and collection bias. Extract structural features from the URL string only. Exclude corpus-derived fields, IDs, site contents and domain identity. Keep related registrable domains together with an offline public suffix list. Report train, validation and test sizes, class support, domain overlap and out-of-sample quality for logistic regression and histogram gradient boosting. Hold all test labels out of ranking and tuning.

The dataset has no observation dates. The inclusive planning range times daily review slots defines capacity on the same static cohort. No invented history or per-day arrivals. All comparisons use the same filters and budget. Never label an unreviewed link safe.

## Analytics contract handoff (`feat/analytics`, 50% gate)

### Verified source and provenance
- **Dataset:** PhiUSIIL Phishing URL Dataset (UCI ML Repository #967), Prasad & Chandra, **CC BY 4.0**
- **Archive URL:** `https://archive.ics.uci.edu/static/public/967/phiusiil+phishing+url+dataset.zip` (`15,376,007` bytes, CSV member `PhiUSIIL_Phishing_URL_Dataset.csv`)
- **Verified ZIP SHA-256:** `0a639fd03aea6308c5b1c10c92aa23c2ce1505447a9137271865cd0badc9a59a`
- **Offline PSL snapshot:** `tldextract 5.4.0`, `.tld_set_snapshot` (SHA-256 `b69315c085d53972724b8f2df111ffc329b0c84fe0a47d62c8c91655cc774a38`), `suffix_list_urls=()`, `cache_dir=False`
- **Label orientation:** Source `label == 0` -> phishing (`is_phishing=1`, positive class); source `label == 1` -> legitimate (`is_phishing=0`, negative class).
- **Evidence version:** `ev_b1163254f56f` (content-hashed from ZIP SHA-256 and derived artifact digests).

### Modules and compact artifacts
- `src/link_sieve/config.py` — provenance constants, label mapping, 49 structural features, descriptors, filter enums, limitations, bounded thread env helper.
- `src/link_sieve/acquire.py` — SHA-256 verified downloader with bounded retries, timeouts, ZIP integrity/traversal checks, and atomic replacement.
- `src/link_sieve/features.py` — deterministic structural URL-string features only (with `lru_cache` over offline `tldextract` snapshot) and opaque SHA-256 `row_id`/`group_key`.
- `src/link_sieve/etl.py` — EDA, deduplication, conflict audit, O(G log G) deterministic stratified group-hash split (70/15/15), `LogisticRegression` and `HistGradientBoostingClassifier` training (fixed settings, no hyperparameter search, bounded threads), ROC-free validation/test metrics, collection-bias slice & sensitivity ablation, and compact artifact writer.
- `src/link_sieve/evidence.py` — offline bundle loader verifying `manifest.json` SHA-256 hashes, schema, and absence of forbidden raw URL/domain columns.
- `src/link_sieve/engine.py` — typed Pydantic v2 scenario engine, reproducible `run_id`, deterministic label-independent ranking `(score DESC, row_id ASC)`, capacity/threshold partition, explicit numerator/denominator rates, ROC-free capture curves, score histogram bins, paginated anonymous queue, and streaming CSV export.
- `src/link_sieve/api.py` — typed FastAPI service with lifespan verification and zero runtime network calls.
- `src/link_sieve/cli.py` — `link-sieve build|verify|serve` CLI.
- `artifacts/` (~668 KB total, runs offline without `data/raw/`):
  - `manifest.json` (`4,998` bytes)
  - `eda.json` (`11,781` bytes)
  - `split_audit.json` (`1,565` bytes)
  - `metrics.json` (`61,843` bytes)
  - `test_evidence.csv.gz` (`587,908` bytes; `31,798` anonymous rows)

### Measured data quality, split, and model summary
- **Raw rows / columns:** `235,795` × `56` (`0` nulls; `0` conflicting-label URLs; `425` duplicate URL strings dropped -> `235,370` modeled rows; `54` non-URL/corpus/ID columns excluded).
- **Grouped split (zero pairwise domain overlap verified):** `175,509` unique opaque registrable-domain groups (`max_rows_per_group = 5,718`).
  - `train`: `169,321` rows (`122,855` groups, `74,914` phishing / `94,407` legitimate, prevalence `0.442438`)
  - `val`: `34,251` rows (`26,327` groups, `13,898` phishing / `20,353` legitimate, prevalence `0.405769`)
  - `test`: `31,798` rows (`26,327` groups, `11,708` phishing / `20,090` legitimate, prevalence `0.368199`)
  - Overlaps: `train_val = 0`, `train_test = 0`, `val_test = 0`.
- **ROC-free test performance (all test labels held out of fitting, tuning, and importance):**
  - `hist_gbdt`: AP `0.998168`, Brier `0.002239`, LogLoss `0.013939` (at `0.50`: `11,641` TP / `8` FP / `67` FN / `20,082` TN; val-selected F1 threshold `0.65`).
  - `logreg`: AP `0.998301`, Brier `0.002484`, LogLoss `0.014343` (at `0.50`: `11,610` TP / `1` FP / `98` FN / `20,089` TN; val-selected F1 threshold `0.30`).
- **Collection bias audit (critical limitation):**
  - `0 / 134,850` legitimate URLs use `http://`, omit `www.`, have a path (`path_depth > 0`), have a query string (`query_length > 0`), or exceed length `58`.
  - On the harder `https_with_www_only` test slice (`20,497` rows, `407` phishing / `20,090` legitimate): `hist_gbdt` AP drops to `0.870066` (recall@0.50 `0.835381`) and `logreg` AP drops to `0.874625` (recall@0.50 `0.759214`).
  - Sensitivity ablation (`hist_gbdt` without `scheme_is_https`, `scheme_is_http`, `has_www_prefix`): test AP remains `0.998227` (Brier `0.004545`) because path/query/length/digit differences also separate the two sources.

### HTTP API endpoints
- `GET /health` — status, `evidence_version`, `integrity_ok`, cohort counts, `runtime_network_requests: false`.
- `GET /api/meta` — source attribution, label mapping, model labels, feature list, filter options & facets, default scenario, limitations, split summary, artifact hashes.
- `GET /api/eda` — full EDA, exclusions, collection bias tables, quantiles by class.
- `GET /api/splits` — grouped split audit and pairwise overlap counts.
- `GET /api/models` — ROC-free validation/test metrics, slice metrics, ablation, logistic coefficients, validation-only permutation importance, calibration bins.
- `POST /api/scenario` & `GET /api/scenario` — reproducible `run_id`, both models on identical filtered cohort & budget, confusion counts (`tp/fp/fn/tn` + `below_threshold`/`deferred_capacity` partition), explicit `{value, numerator, denominator, defined}` rates, and `hist_gbdt - logreg` deltas.
- `GET /api/scenario/curve` — ROC-free capacity/capture curves (`capture_at_capacity_roc_free`) for both models plus random baseline, oracle upper bound, and budget/threshold markers.
- `GET /api/scenario/distribution` — equal-width score histograms on `[0, 1]` split by truth for both models.
- `GET /api/scenario/queue` — paginated anonymous ordered queue (`rank`, opaque `row_id`, `score`, `other_model_score`, `decision`, `truth`, `outcome`, anonymous descriptors).
- `GET /api/scenario/export.csv` — streaming CSV of the complete filtered queue matching `X-Run-Id`, order, decisions, and totals identically (with spreadsheet formula-injection guard).

### Exact commands
```powershell
# Cold ETL rebuild from UCI 967 ZIP (uses cached verified ZIP; add --refresh to re-download)
uv run link-sieve build --mode cold --max-threads 1

# Warm ETL check (reuses verified offline artifacts in ~0.18s)
uv run link-sieve build --mode warm

# Verify offline artifact manifest and SHA-256 checksums
uv run link-sieve verify

# Run offline tests (no network, no data/raw/ required) and lint
uv run pytest
uv run ruff check src tests

# Start FastAPI server (default http://127.0.0.1:8000)
uv run link-sieve serve --host 127.0.0.1 --port 8000
```

### Verification and error behavior
- `uv run link-sieve build --mode cold --max-threads 1`: rebuilt in `87.122s`, verified zero domain overlap, zero raw URL leakage.
- `uv run link-sieve build --mode warm`: reused verified artifacts in `0.182s`.
- `uv run link-sieve verify`: verified `ev_b1163254f56f` (`31,798` test rows).
- `uv run pytest`: `16 passed in 6.08s` (offline; covers checksum/retry/traversal failures, offline PSL grouping, edge-case URL parsing, manifest tampering, raw URL/domain leakage guard, ROC-free check, label-independent ranking, tie-breaking, capacity/threshold/empty-cohort rates, run ID normalization, API contract, CSV reconciliation, and 422 validation errors).
- `uv run ruff check src tests`: `All checks passed!`.
- Runtime errors surface explicitly: `503` on missing/tampered artifacts, `422` with JSON-safe details on invalid scenario inputs, `value: null, defined: false` on zero-denominator rates and empty cohorts.
