# Reference measurements

This directory contains one fixed public-data reconstruction protocol, not a reproduction of the unavailable original numerical results. The dataset split seed is 2027 and the optimization seeds are 7, 19, and 43. The configuration and experiment source signature are recorded in `environment.json`.

- `data_manifest.csv`: stable row identifiers, original public-file identifiers, domain/class labels, source groups, filename-derived slide prefixes, input hashes, and train/validation/test assignment. These are image identifiers, not patient identifiers.
- `data_summary.json`: actual counts and model-input/manifest checksums; histogram of inferred histology slide prefixes.
- `data_exclusions.csv`: excluded conflicts or exact duplicate inputs. A header-only file means none were found under the specified checks.
- `checkpoints/seed-*/`: model metadata, validation histories, and federated client assignments. Binary `.pt` files are supplied in the separate weights archive and ignored by Git.
- `evaluation-seed-*.json`: all per-domain, per-model, per-attack metrics, confusion matrices, and per-class counts.
- `predictions-seed-*.csv.gz`: each held-out prediction. `row` joins to the manifest; `y_true` and `y_pred` are zero-based domain-local labels. For `routed`, a wrong domain is recorded as `y_pred=-1`; `routed_domain` uses 0=histology, 1=cytology, 2=MRI. A wrong domain cannot be counted as correct just because local class numbers coincide.
- `metrics_by_seed.csv`, `summary.csv`, `per_class_metrics.csv`: audited numerical results. Aggregate values are means and sample standard deviations over optimization seeds; they are not patient confidence intervals.
- `resources.json`: active/resident parameter counts, Conv2d/Linear MACs, and one-thread CPU latency statistics measured using protocol seed 7. Timing excludes preprocessing and model loading.
- `communication.json`: actual tensor payload bytes for full federated runs and the validation-selected rounds. Bytes include all rounds, even after the selected checkpoint; teacher distribution and transport overhead are excluded.
- `client_partitions.csv`, `client-label-counts-*.csv`, `figures/`: inspectable source-group allocations and generated figures.
- `validation_audit.json`, `artifact_verification.json`: independent prediction/selection/checksum checks and final PDF page checks.

Mode names are `teacher`, `ce` (label-only student), `logitkd`, `fullkd`, `shared` (one encoder/three known-domain heads), `fediid` (balanced FedAvg), `fedkd` (Dirichlet 0.3 FedAvg), and `routed` (hard-routed centralized full-KD bank). Attack keys are `clean`, `fgsm`, and `pgd`; the frozen PGD configuration uses ten steps and one random start.

Use a different results directory for fresh runs. Preserve the shipped reference files when comparing another platform or protocol. Strict archival hashes check file bytes, not approximate numerical agreement across hardware.
