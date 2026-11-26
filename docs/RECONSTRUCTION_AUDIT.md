# Changes from the supplied draft

The input was `CISIS_poate_.pdf`, 16 pages, titled *TriMed-Mux: A Cross-Domain Mixture-of-Experts Framework for Frugal and Robust Medical Image Analysis*, with anonymous author/institution placeholders. It described a blueprint but supplied no executable code, checkpoints, train/validation/test manifests, random seeds, local client partitions, complete architectures, or timing environment. The user explicitly authorized a public-data, documented reconstruction and replacement of results by the measured outcomes.

| Source issue or claim | Prepared implementation/manuscript |
|---|---|
| 16 pages, with references ending on page 16 | Two independently compiled publisher-class versions, each checked to stay within 12 pages including references. No margin/font compression. |
| Named EDoViT-Alz, Bionnica, BOVNet teachers | Fully specified independent residual CNN teachers. The missing named models are not relabeled as implemented. |
| Unspecified dataset extraction/splits | Pinned public archives, exact-input audit, fixed manifests, three seeds, explicit group policy. |
| MRI reference to Afzal et al. without exact data/extraction | Explicit replacement by the pinned Falah/Alzheimer_MRI 2D release, with no verified subject independence. |
| Endoscopy, histology, cytology, and 3D MRI inconsistently described | Actual experiments use colorectal tissue tiles, isolated cervical cells, and 2D brain MRI. No endoscopic or 3D experiment is claimed. |
| Weighted sum of expert outputs across different diagnoses | Correct disjoint union of 8/5/4 labels. Hard top-one dispatch; domain errors count as errors. |
| Pipeline figure suggests simultaneous modality fusion | One-image pipeline; no paired modalities, cross-modal attention, or patient fusion. |
| Distillation, feature transfer, and optional FL described without execution details | All implemented, with CE/logit/full-KD ablations, shared encoder, balanced/Dirichlet FedAvg, real held-out predictions. |
| Teachers described as performance upper bounds | Capacity reference only; smaller models may outperform teachers. |
| Generic cost regularizer, pruning, quantization, low-rank adaptation | Fixed compact architecture and measured parameter/MAC/payload costs. Unexecuted techniques removed from empirical claims. |
| Original tables/curves assert consistently superior utility and adversarial resilience | All original values removed from the new Results section. New numbers and text come from actual reruns, including unfavorable outcomes. |
| Histology TriMed-Mux accuracy appears as 94.29% in one table and 96.20% in another without matching protocols | Neither value is treated as a target to match or a reproduced result. |
| Adversarial retention score used to support robustness | Explicit pixel-space FGSM plus iterative PGD, expert and composed attacks, no robustness guarantee. |
| Privacy-preserving, deployment-ready, cross-site robustness language | Qualified simulation and image-level benchmark conclusions; no clinical, institutional, or formal privacy validation claimed. |
| Broad/partly indirect background references | Shorter, directly relevant primary sources for KD, FedAvg, depthwise/shuffle operations, normalization, attacks, and datasets. |
| Missing author metadata | User-confirmed faculty, emails, HRIA funding; ORCID identifiers independently checked. |

## Metadata and format verification

- Diogen Babuc: 0009-0000-5126-6480; diogen.babuc@e-uvt.ro.
- Teodor-Florin Fortiș: 0000-0002-3143-8908; florin.fortis@e-uvt.ro.
- Faculty of Computer Science, West University of Timișoara, Romania. The faculty wording, both emails, and HRIA/MySMIS 351416 funding were confirmed by the user.
- The user confirmed that neither author has relevant competing interests; the final manuscript includes that declaration. Diogen Babuc is marked as corresponding author.
- ORCID corroboration: [publisher Crossmark author record](https://crossmark.crossref.org/dialog/?doi=10.1007/978-3-032-19105-2_17).
- AINA 2027 author instructions specify a 12-page main-conference limit including figures, tables, and references. The downloaded template contains `svproc.cls`, not `llncs.cls`; the announced series is LNDECT. Therefore `aina.tex` is supplied in addition to the specifically requested `main.tex` LLNCS version.
- Conference dates: 24-26 March 2027, Polytechnic University of Tirana, Albania. The main-conference submission deadline shown when checked on 26 November 2026 was 25 November 2026. The package performs no submission and does not imply that a late submission will be accepted.

Sources: [AINA author instructions](https://voyager.ce.fit.ac.jp/conf/aina/2027/Papersummit), [AINA homepage](https://voyager.ce.fit.ac.jp/conf/aina/2027/), [LLNCS class](https://ctan.org/pkg/llncs).

## What validation means here

Validation establishes that the supplied executable protocol runs, the data/split artifacts are auditable, metrics match stored predictions, attack bounds and aggregation invariants are tested, and the delivered PDF layout/page counts were inspected. It does not establish exact replication of the unavailable original system, patient-level independence, novelty relative to all literature, clinical validity, or conference acceptance.
