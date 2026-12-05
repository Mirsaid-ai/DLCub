# Report assembly and build

`main.tex` assembles A and B's committed fragments using the ICLR 2024 style with
`\iclrfinalcopy` enabled. Author names remain TODO. Missing C sections and final
test results have explicit owner C placeholders. `b_numbers.tex` is loaded in
the preamble because B's earlier sections use its generated macros.

From the repository root, with the project Python environment:

```powershell
python scripts/build_report.py
```

The driver uses `pdflatex`, `bibtex`, then `pdflatex` twice when available.
Otherwise it uses Tectonic, which manages TeX and BibTeX reruns. It saves
`report/main.pdf` on success and records total pages, body pages against the
nine-page limit, and unresolved-reference diagnostics in
`results/a_report_build.json`. Compiler output is in `report/main.build.log`.

## Current validation

- The full test suite passed: 66 passed, 2 skipped. Both skips are cross-checks
  waiting for C's shared evaluator.
- The two bibliographies contain 15 entries, with no duplicate keys or missing
  citation keys in the source fragments.
- B's files and the protected shared modules match commit `02080e1`.
- The trainval fit-only check passed and produced no test inference or metrics.

## Compilation remains blocked

This machine exposes Tectonic but no `pdflatex`/`bibtex` installation was found.
Actual compilation was attempted. Tectonic could not finish generating its
LaTeX format: the support file `loadhyph-ka.tex` was unavailable in the local
cache, and the download connection to
`https://relay.fullyjustified.net/default_bundle_v33.tar` failed. Using the
official direct bundle at
`https://data1.fullyjustified.net/tlextras-2022.0r0.tar` also failed to download
its index.

No PDF was produced. Total pages, remaining body pages, and compiled-reference
resolution therefore remain unverified; the JSON records them as null.
The report still needs a successful build with access to the support bundle
or a complete local TeX installation.

## Integration notes

The report includes A's new paired analysis alongside B's existing discussion
of ablation (c). B's text remains unchanged; B should review its individual
configuration and word-order interpretations against the new paired results
before the final edit. B's retrieval columns need B's local embedding archives.
