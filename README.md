# TriMed-Mux

A complete, measured reconstruction of a three-domain medical-image routing and distillation blueprint. The implementation uses an image-domain router, separate 8/5/4-class experts, small split-mixer students, independently trained residual teachers, and a five-client FedAvg simulation.

**Research status:** this is an independently specified reconstruction. It does not replicate unavailable Bionnica, BOVNet, or EDoViT-Alz checkpoints, and none of the original draft's numerical tables are represented as reproduced. The paper reports the new experiments shipped in `results/paper/`. It is prepared for author review and AINA 2027 submission; it is not an accepted paper or a clinically validated system.

Authors: [Diogen Babuc](https://orcid.org/0009-0000-5126-6480) and [Teodor-Florin Fortiș](https://orcid.org/0000-0002-3143-8908), Faculty of Computer Science, West University of Timișoara. Contact: diogen.babuc@e-uvt.ro; florin.fortis@e-uvt.ro.

## What is included

- Source code for data download/audit/splitting, every model, all training losses, centralized and federated training, hard routing, FGSM/PGD, inference, and report generation.
- Fixed configuration, pinned download checksums, split and client manifests, three-seed training histories, held-out predictions, per-class scores, measured resources, and a machine-readable validation audit.
- Two manuscripts sharing the same content and generated numerical tables: `paper/main.tex` uses the requested LLNCS class; `paper/aina.tex` uses the **svproc template actually linked by AINA 2027**. Both final PDFs are checked against the 12-page limit, including references.
- Tests, CI, citation metadata, code license, dataset attributions, model card, and a detailed reconstruction audit.

Raw images are downloaded separately. A compact seed-7 inference bank is included in `artifacts/`; the companion checkpoints archive restores all 60 research checkpoints, which are excluded from Git by `.gitignore`.

## Measured outcome

The full-KD students reach mean known-domain test accuracy of **80.10%, 82.37%, and 59.61%** for histology, cytology, and MRI. They use approximately 15.19 times fewer parameters per task than the teachers, but label-only training is more accurate, routed CPU inference is slower, and PGD-10 reduces full-KD accuracy to at most 0.43%. These findings are reflected in the manuscript. See the [complete measured results](docs/RESULTS.md) and [executed validation checks](docs/VALIDATION.md).

## Install

The measured reference environment is Python 3.12.3, CPU PyTorch 2.13.0, and the versions in `requirements.txt`. Use a clean virtual environment. Optional acceleration packages from an existing Conda environment are not required.

```bash
python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# Windows PowerShell: .\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements-dev.txt
python -m pip install -e . --no-deps
python -m pytest -q
```

The validated reference protocol is CPU-only. Set `threads` in a copy of the YAML for another CPU allocation; changes to the configuration or experiment source create a different signature. Do not mix their checkpoints with the supplied paper run. CPU timing is machine-dependent and is not an edge-device benchmark.

## Reproduce from public inputs

Run commands from the repository root. Downloads total about 709 MB and need no account credentials. Allow additional space for the resized cache, intermediate downloads, checkpoints, and figures. Runtime depends on the CPU; the full protocol trains 60 checkpoints over three optimization seeds.

```bash
trimed-mux download
trimed-mux prepare --results-dir results/rerun
trimed-mux train --results-dir results/rerun
trimed-mux evaluate --results-dir results/rerun
trimed-mux report --results-dir results/rerun
python scripts/verify_artifacts.py --results-dir results/rerun
```

`download` resumes byte-range transfers where supported and requires SHA-256 matches. `prepare` decodes and resizes the real images, audits exact duplicates, and writes deterministic splits. `train` selects checkpoints only from validation macro-F1; `evaluate` uses the held-out test pixels for model scoring. `report` recomputes metrics independently from all saved prediction files and generates every numerical table, abstract accuracy, and plotted score used by the paper.

The fresh run uses `results/rerun` to preserve the supplied reference measurements in `results/paper`. `report` updates the shared paper's generated files; compile the PDFs again after regenerating them. Use a new results directory after changing hardware, library versions, code, or configuration. Signatures and archival file hashes are strict byte-level checks, and exact floating-point agreement across platforms is not promised. Git attributes preserve the shipped audit bytes across checkouts.

Use `--data-dir`, `--cache-dir`, or `--results-dir` to keep large artifacts outside the repository. Example:

```bash
trimed-mux prepare --data-dir /path/to/raw --cache-dir /path/to/cache --results-dir results/rerun
trimed-mux train --cache-dir /path/to/cache --results-dir results/rerun
trimed-mux evaluate --cache-dir /path/to/cache --results-dir results/rerun
```

Training can resume at the boundary of completed model runs. An interrupted individual run restarts deterministically; optimizer states are not used as resume checkpoints. A signature mismatch is an error, not permission to overwrite unrelated experiments.

## Inspect or use the measured models

The compact bank works without restoring the baseline checkpoints:

```bash
python scripts/predict_image.py --image /path/to/image.png
```

It loads only one router and three students and executes one selected expert. Protocol seed 7 is exported by convention, not selected from test scores. To reevaluate baselines, extract the companion checkpoints ZIP **into this repository root**, preserving `results/paper/checkpoints/seed-*/`. Verify with:

```bash
python scripts/verify_artifacts.py --checkpoints
trimed-mux predict --image /path/to/image.png --seed 7
```

The output is a domain, a domain-specific class, and uncalibrated model probabilities. The router always chooses one of the three known domains; it cannot reject unseen modalities. This command is for benchmark inspection, not diagnosis.

The general `trimed-mux predict` command is a benchmark inspection helper that loads the complete experiment models. For the small inference-only path, use `scripts/predict_image.py`. To export another trained seed, run `python scripts/export_bank.py --seed 19 --output artifacts/trimed_mux_seed19.pt` after restoring its checkpoints.

The supplied PDF page counts can also be checked with `python scripts/verify_artifacts.py --pdfs`. Add `--checkpoints` to validate all 60 binary weight hashes after restoring the weights archive.

To regenerate only the paper figures/tables, run `trimed-mux report`. The included predictions, evaluation JSONs, resource measurements, and small checkpoint metadata are sufficient. Raw images, binary weights, and retraining are not needed for report regeneration.

## Compile / Overleaf

See `paper/README.md`. Upload the Overleaf ZIP as a new project, select **XeLaTeX**, and choose `main.tex` for LLNCS or `aina.tex` for the conference-linked svproc variant. Both use unchanged publisher classes and normal margins/type sizes. With a local TeX distribution:

```bash
cd paper
latexmk -xelatex main.tex
latexmk -xelatex aina.tex
```

The conference website checked on 26 November 2026 lists a main-conference deadline of 25 November 2026. Any extension or late submission must be confirmed with the organizers. Sources: [AINA dates](https://voyager.ce.fit.ac.jp/conf/aina/2027/) and [AINA author instructions](https://voyager.ce.fit.ac.jp/conf/aina/2027/Papersummit). No submission, GitHub upload, or copyright signature is performed by this package.

## Scientific limits

Histology is an eight-class image-level benchmark; background occurs in only two filename-derived slide groups, preventing a three-way slide-disjoint split covering all classes. Cytology keeps crops from the same source image together, but patient/slide independence is not established. The public MRI release lacks subject identifiers. The data are unpaired 2D images, so the system does not perform 3D or patient-level multimodal fusion.

Federation is a single-machine public-data simulation after centralized teacher pretraining, with no differential privacy or secure aggregation. The measured attack suite uses one pixel-space budget and one PGD restart, and does not certify robustness. Smaller parameter counts do not guarantee lower CPU latency. See `docs/MODEL_CARD.md`, `docs/METHODOLOGY.md`, and `docs/RECONSTRUCTION_AUDIT.md` before interpreting the scores.

## Publish to GitHub later

Create an empty repository in your own account, then initialize and push this folder. Check dataset attribution, the proposed MIT code license, author declarations, and any publisher requirements before publication. The prepared folder contains no remote URL, token, private dataset, or fabricated DOI. Add a repository URL to `CITATION.cff` after it exists. Weights are optional and small enough for a separate release asset; raw images should remain outside Git.
