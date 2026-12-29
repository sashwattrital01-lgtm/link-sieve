# LinkSieve · implementation brief

**Decision.** A security operations lead has limited review capacity. Compare two ways to rank a fixed set of links, measure how many phishing cases reach review and inspect the trade-off in legitimate referrals. Historical research only. No site visits, inbox integration, active scans or automatic link blocking.

## Phase ownership

Read this file and ARCHITECTURE.md before contributing. One writer per branch. The analytics specialist owns Python packaging, ETL, EDA, model validation, FastAPI and backend tests on feat/analytics. Include a compact evidence bundle for a fresh offline launch. Record actual source, modules, commands, schema, endpoints, verification and limitations below. The lead verifies the 50% gate before building web/, report experience, Docker, documentation and CI on feat/ui. Read-only contributors return notes to the lead.

## Evidence

Use the [PhiUSIIL dataset](https://archive.ics.uci.edu/dataset/967/phiusiil+phishing+url+website) by Prasad and Chandra, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The ZIP is https://archive.ics.uci.edu/static/public/967/phiusiil+phishing+url+dataset.zip . Never visit URLs inside the data. Interpret source label 0 as phishing and 1 as legitimate. Analyze duplicates, conflicts, quality, imbalance, feature distributions and collection bias. Extract structural features from the URL string only. Exclude corpus-derived fields, IDs, site contents and domain identity. Keep related registrable domains together with an offline public suffix list. Report train, validation and test sizes, class support, domain overlap and out-of-sample quality for logistic regression and histogram gradient boosting. Hold all test labels out of ranking and tuning.

The dataset has no observation dates. The inclusive planning range times daily review slots defines capacity on the same static cohort. No invented history or per-day arrivals. All comparisons use the same filters and budget. Never label an unreviewed link safe.
