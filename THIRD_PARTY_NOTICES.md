# License scope and third-party material

The root MIT license covers the newly written Python implementation, tests, and software documentation. It does not relicense datasets, Springer template files, or the scientific manuscript. Manuscript copyright remains with the authors, subject to any later publishing agreement. Review the proposed code license before publication if another license is preferred.

- `paper/llncs.cls` and `paper/splncs04.bst`: Springer LLNCS 2.26, obtained from CTAN. Copyright 1996-2025 Springer, CC BY 4.0. The original notice is retained in `third_party/llncs_README.md`.
- `paper/svproc.cls` and `paper/splncs03.bst`: unchanged files from the author template linked by AINA 2027. Springer notices and `third_party/svproc_readme.txt` are retained. These are publisher authoring materials, not part of the new MIT implementation.
- Kather-5000: CC BY 4.0; cite Kather et al., DOI 10.1038/srep27988 and dataset DOI 10.5281/zenodo.53169.
- SIPaKMeD: the official site permits experimental use with citation to Plissiti et al., ICIP 2018, DOI 10.1109/ICIP.2018.8451588. The selected Kaggle crop mirror has no additional verified license. Do not infer that the code license permits data redistribution.
- Falah/Alzheimer_MRI: the pinned Hugging Face dataset card declares Apache-2.0. This records the release's declaration; it does not independently establish the provenance or consent of the underlying scans.

Raw medical images and the supplied source PDF are excluded from the distributed repository and Overleaf package. Training weights are supplied separately and should retain dataset attribution and the research-use limitations in `docs/MODEL_CARD.md`.
