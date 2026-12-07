# Report build

`main.tex` assembles the ICLR 2024 report for Lang Peng, Mir Ravilov, and
Yuanzhao Yang. The checked-in figures and tables are sufficient for building
the PDF. Run this from the repository root with the project environment:

```bash
python scripts/build_report.py
```

The build uses pdfLaTeX and BibTeX when installed, or Tectonic as a fallback.
It writes `report/main.pdf` and records page counts and reference checks in
`results/a_report_build.json`. The body-page count excludes references and
supplementary tables and figures.

The official test configuration is recorded in each test JSON. Each test
prediction archive contains the original image filenames, ground truth, and
predicted species. `python -m scripts.final_report` regenerates the tables and
figures when run with the final evaluation embeddings and the downloaded
dataset present. See the repository README for refitting commands.
