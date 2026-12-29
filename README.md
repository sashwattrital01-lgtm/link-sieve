# LinkSieve

[![Verify LinkSieve](https://github.com/sashwattrital01-lgtm/link-sieve/actions/workflows/verify.yml/badge.svg)](https://github.com/sashwattrital01-lgtm/link-sieve/actions/workflows/verify.yml)

**How many phishing links would reach an analyst with 100 reviews a day?** LinkSieve turns a labeled URL benchmark into a staffing exercise. Compare two rankings, work backward from a capture target, inspect missed cases, and export the evidence behind the decision.

[Run locally](#run-locally) · [Read the audit](#why-the-default-group-is-harder) · [Mobile view](docs/planner-390.png) · [Model audit](docs/audit-1440.png)

![LinkSieve planner with daily slots, ranking comparison and links on both sides of the cutoff](docs/planner-1440.png)

## The decision

A seven-day plan at 100 reviews per day provides 700 slots. In the matched group, logistic regression puts **127 of 175** known phishing links into those slots. The other **573** are legitimate referrals. The first 700 boosted-tree results contain **122** phishing links. Both use a minimum score of zero.

| Question | Result on the matched test group |
|---|---:|
| What share of phishing cases reaches review? | 72.6% |
| What share of the 700 reviews finds phishing? | 18.1% |
| What does the next block of 100 reviews add? | 0 phishing cases |
| How many reviews first reach 75% capture? | 2,480 |
| What daily limit covers that rank over seven days? | 355 |

This exposes the cost of a higher capture target. The calendar controls capacity on a **fixed, undated cohort**. The data does not describe how links arrive, what review costs, or how well a particular team would perform. Nothing is blocked automatically. Unreviewed links remain unreviewed.

## Why the default group is harder

All 134,850 legitimate entries in the source have a www prefix, HTTPS and a homepage path. A classifier can benefit from collection patterns that would be unreliable in an inbox. LinkSieve starts with **matched homepages** to make this limitation visible. It restricts both labels to HTTPS domain hosts with a www prefix, zero path depth, no query or fragment contents and no explicit port. It does not match individual positive and negative examples one-to-one.

| Held-out group | Phishing / total | Logistic average precision | Boosted-tree average precision |
|---|---:|---:|---:|
| All links | 11,708 / 31,798 | 99.83% | 99.82% |
| Matched homepages | 175 / 20,265 | 67.10% | 66.66% |

Class prevalence also changes, from 36.82% to 0.86%. The difference in scores cannot be attributed to any single feature. Among matched links, the paired 95% bootstrap interval for boosted trees minus logistic regression spans **−1.95 to +0.85 percentage points**. It includes zero. This benchmark provides no clear winner on matched average precision.

The [stored metrics](artifacts/metrics.json) include a separate ablation that removes the two protocol indicators and www flag. The remaining features can still encode collection differences. Model scores order the queue and should not be treated as calibrated probabilities for new traffic.

## Run locally

The repository includes the compact, checksum-verified test evidence. You only need network access for installing dependencies or rebuilding from UCI. The core dashboard requires no external services or credentials.

### Docker

```sh
docker build -t linksieve .
docker run --rm -p 127.0.0.1:8000:8000 linksieve
```

### Python and Node

Use Python 3.11, uv and Node 24 or a compatible current version. On Windows, the [PowerShell launcher](run.ps1) performs these steps.

```sh
git clone https://github.com/sashwattrital01-lgtm/link-sieve.git
cd link-sieve
uv sync --frozen --dev
npm --prefix web ci --ignore-scripts
npm --prefix web run build
uv run link-sieve verify
uv run link-sieve serve --host 127.0.0.1 --port 8000
```

Open [the planner](http://127.0.0.1:8000) or [the API schema](http://127.0.0.1:8000/openapi.json). To develop the client, start the API on port 8000 and run `npm --prefix web run dev` in a second terminal. The development server proxies API calls.

### Two-minute walkthrough

1. Start with **Matched homepages**. Move over the chart or use its arrow keys to compare both rankings. The marker represents actual selections after the minimum score is applied.
2. Choose **75%** and apply the suggested daily capacity. Change the minimum score to see when the goal becomes unreachable.
3. In **Review queue**, select **Missed phishing** or **False alarms**. Expand a row to compare scores and structural evidence. IDs are opaque. There are no clickable source URLs.
4. Open **Model audit** to compare populations and uncertainty. **Export** downloads the full filtered ranking in CSV or a one-page PDF. Both carry the run ID. The queue's local decision filter narrows inspection only.

## Architecture

```mermaid
flowchart LR
  A[UCI 967 archive] --> B[Checksum and local cache]
  B --> C[Deduplicate and extract URL structure]
  C --> D[Disjoint domain groups]
  D --> E[Fit two models and validate]
  E --> F[Held-out scores and label audit]
  F --> G[Matched domain bootstrap]
  F --> H[Verified evidence bundle]
  G --> H
  H --> I[FastAPI ranking and target solver]
  I --> J[React planner and queue]
  I --> K[PDF and CSV]
```

### Evidence and methods

- **Ingestion.** The source has 235,795 rows. Remove 425 exact duplicate rows. Drop conflicting URLs if detected. No conflicting labels were found here. The pipeline interprets the original label 0 as phishing and uses 1 as the internal positive class. No link in the dataset is contacted.
- **Splitting.** Group by registrable domain using a bundled offline public suffix snapshot. Assign whole groups using a seeded ordering stratified by majority label and whether the group contains multiple links. The split contains 169,321 training rows, 34,251 validation rows and 31,798 test rows. Pairwise group overlap is zero. See [split audit](artifacts/split_audit.json).
- **Models.** Use 49 structural features, including length, character composition and path depth. Exclude source identifiers, domain names, page content and corpus-derived probabilities. Standardized logistic regression uses $p=1/(1+e^{-(b+w^Tx)})$. Histogram gradient boosting adds trees to a log-odds score. Select diagnostic F1 thresholds on validation data. Replay test scores at six decimal places, breaking ties by opaque row ID.
- **Review policy.** For $D$ inclusive days and $s$ slots per day, select the first $k=\min(Ds,N_{eligible})$ rows at or above the score floor. Capture is $TP/(TP+FN)$, review precision is $TP/(TP+FP)$, and average precision is $\sum_i (R_i-R_{i-1})P_i$. An undefined denominator displays as a dash. KPI changes compare against the other model under the same settings.
- **Inverse calculation.** For target fraction $q$ and $P$ known positives, find the first rank $r$ with $\lceil qP\rceil$ cumulative positives. The daily minimum is $\lceil r/D\rceil$. If the floor excludes that rank, offer the largest feasible floor. The solver also accounts for the least favorable ordering of ties. This is a retrospective calculation using known labels.
- **Uncertainty.** Sample the 19,952 matched test domains with replacement 400 times using seed 218. For each draw, apply the same domain multiplicities to both rankings. Report the 2.5th and 97.5th percentiles of average precision and paired differences. These intervals condition on the already fitted models and the source population.

### API and verification

```sh
curl "http://127.0.0.1:8000/api/plan?matched=true&target=75&ranker=logreg&daily_slots=100&threshold=0"
uv run ruff check src tests
uv run pytest -q
cd web
npx playwright install chromium
npm test
```

For browser tests, leave the built application running at port 8000 or set `APP_URL`. Tests cover desktop and mobile, keyboard chart inspection, lower score floors, capacity targets, failed requests, cohort changes, paging and real downloads.

| Route | Output |
|---|---|
| `GET /health`, `GET /api/meta` | Evidence version, status and schema metadata |
| `GET /api/eda`, `/api/splits`, `/api/models` | Exclusions, disjointness and performance |
| `GET /api/plan` | Scenario totals, capacity goals and tie sensitivity |
| `GET /api/scenario/curve`, `/api/scenario/distribution` | Capture coordinates and score bins |
| `GET /api/scenario/queue` | Ranked records with optional decision or outcome filters |
| `GET /api/report.pdf`, `/api/scenario/export.csv` | Brief and complete ranking, identified by evidence and inputs |

The [architecture](ARCHITECTURE.md) and [handoff](CONTEXT.md) document the service contract. The planning goal has its own identifier because changing the goal alone does not change the underlying queue.

### Rebuild the evidence

Run from the repository root. The cold build downloads and verifies the pinned archive, then fits the models. The warm path can reuse the validated evidence. Keep raw inputs and serialized training files in the ignored local cache.

```sh
uv run link-sieve build --mode cold --max-threads 1
uv run link-sieve build --mode warm
uv run link-sieve verify
```

See the [manifest](artifacts/manifest.json) for the source checksum, dependencies, features and artifact digests. Rebuilding on other platforms can produce different floating point details. The checked-in bundle fixes the release results.

## Attribution and demo

Arvind Prasad and Shalini Chandra, [PhiUSIIL Phishing URL (Website)](https://archive.ics.uci.edu/dataset/967/phiusiil+phishing+url+website), UCI Machine Learning Repository, 2024. [Research paper](https://doi.org/10.1016/j.cose.2023.103545). The dataset is licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The derived evidence removes identifiers, transforms labels, and adds model scores and evaluation summaries.

The included screenshots show the actual app. To refresh them, run the release locally, reset the planner and capture the full page at 1440 px and 390 px. Capture the audit in light mode. This release is self-hosted. For a public demo, deploy the container behind HTTPS, check the health endpoint and replace this note with the verified deployment URL.
