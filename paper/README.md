# Manuscript / Overleaf instructions

- `main.tex`: requested LLNCS class (`llncs.cls` 2.26, official CTAN release).
- `aina.tex`: unchanged `svproc.cls` from the template linked by AINA 2027. This is the conference-linked format, distinct from LLNCS. AINA announces Springer LNDECT proceedings.
- `content.tex`, `authors.tex`, `references.bib`: shared scientific text and user-confirmed author metadata.
- `generated/`: measured numerical tables, abstract macros, and results discussion. Do not change numeric values here manually; regenerate from the experiment artifacts.
- `figures/`: publication figures generated from the same experiment artifacts.

Upload the supplied Overleaf ZIP using **New Project > Upload Project**. Select **XeLaTeX** as the compiler and choose `main.tex` or `aina.tex` as the main document. The package includes both class files and bibliography styles; no external image downloads or private fonts are required.

Local builds with a TeX distribution:

```bash
latexmk -xelatex main.tex
latexmk -xelatex aina.tex
```

The delivered PDFs were compiled with Tectonic 0.17.0 (XeTeX engine), using the publisher classes, default text blocks, standard text sizes, and bibliography styles. Both final PDFs are checked to be at most 12 pages including references. If switching compiler or TeX release, check the count and rendering again.

Both delivered variants contain **11 pages including references**. All distinct rendered pages were visually inspected; the final font/rendering audit is in `../results/paper/pdf_qa.json`.

The LLNCS and svproc files are supplied for authoring under the publisher's terms; see `../THIRD_PARTY_NOTICES.md`. Conference eligibility, copyright forms, and any late-submission permission remain with the authors. No acceptance, DOI, EDAS identifier, or signed form is fabricated. The HRIA funding, contact metadata, and absence of relevant competing interests were confirmed by the user. Figure alternatives are supplied in `alt_text.txt`.
