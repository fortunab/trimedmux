# Validation of the delivered reconstruction

Reference date: 26 November 2026. Experiment signature:
`fc9ee45d1284a253a6d25f770d4a6652ea0b35e927b6714c6967c339e9ba6874`.

## Executed checks

- Download checksums and decoded-input audit passed for 15,449 public images.
  No exact resized-input duplicates or label conflicts were found by the stated
  audit. This does not prove patient independence.
- Nine automated invariant tests passed: domain-local metrics, group separation,
  weighted aggregation, client partitions, distillation direction and detached
  teachers, attack bounds, and execution of exactly the selected expert.
- All 60 model runs completed on real data for optimization seeds 7, 19, and 43.
  Checkpoint selection was checked against validation macro-F1 histories, with
  earliest-maximum tie handling. All binary checkpoint hashes were verified.
- All 216 domain/model/attack/seed groups were independently recomputed from
  222,840 saved held-out prediction rows. Coverage, true labels, wrong-domain
  errors, confusion matrices, aggregate metrics, client assignments, and tensor
  communication formulas passed the artifact verifier.
- The seed-7 compact export exactly matched the clean reference predictions on
  all 3,095 held-out images. Forward hooks counted exactly one expert execution
  per image. Its SHA-256 is
  `5d66338d129bdc9ae25cce3b448525d41c4d513dd3a15ec302474ee603f11d7c`.
- The standalone image CLI was run on original public TIFF, BMP, and MRI image
  bytes, one example per domain. Preprocessing and predictions matched the
  corresponding reference rows.
- An editable package build/install and the installed CLI help command passed
  in a local verification virtual environment sharing the installed scientific
  dependencies. This was not a new download/install of every dependency.
- Both publisher-class manuscripts compiled to 11 pages including references.
  Their 136-word abstracts, embedded fonts, references, numeric placeholders,
  and absence of overfull boxes were checked. All distinct rendered pages were
  visually inspected. Pages 2-9 are pixel-identical between variants.

The reference runtime is Python 3.12.3 and CPU PyTorch 2.13.0 on Windows,
AMD Ryzen 7 4800H, eight physical cores and sixteen logical processors.
Training used four threads per independent run. Timing used one thread, protocol
seed 7, with other training/evaluation jobs stopped. Exact versions and hardware
are in `results/paper/environment.json` and `hardware.json`.

## Inspectable evidence

`results/paper/validation_audit.json` records prediction and generated-file checks.
`artifact_verification.json` records the final artifact checks.
`inference_export_verification.json` and `real_image_cli_verification.json`
record inference equivalence. `pdf_qa.json` records rendering/font checks.
Original inputs are referenced by checksums and downloaded separately.

After restoring the companion checkpoint archive into the repository root:

```bash
python scripts/verify_artifacts.py --checkpoints --pdfs --bank
```

To recheck exported predictions after preparing the public-data cache:

```bash
python scripts/verify_inference_export.py --cache-dir data/cache
```

GitHub Actions and a Dockerfile are supplied; remote CI and a Docker build were
not run in this session. No external replication, new-site testing, patient-level
validation, or clinical evaluation is claimed. See the methodology and model card
for the split, federation, and attack-suite limitations.
