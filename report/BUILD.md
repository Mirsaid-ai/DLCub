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

## Build verified 2026-12-06

The document was compiled successfully on a Linux host with TeX Live
(`pdflatex` -> `bibtex` -> `pdflatex` x2). `report/main.pdf` is the result and is
committed so the team can read it without a local TeX installation.

| | |
| --- | --- |
| Total pages | 9 |
| Body pages (before references) | 8 |
| Unresolved citations or references | 0 |
| Overfull boxes | 0 |
| LaTeX warnings | 0 |

Both bibliographies resolve, the ICLR style applies, and every figure and table
renders.

### Page budget is the live risk

The ICLR style's native body limit is nine pages and eight are already used,
while the abstract, introduction, literature-review item (ii), the attribute
model's method text, the final test results, and ablation (b) are all still
missing. Those sections will not fit in the remaining page. Either confirm with
the TA whether the nine-page limit applies to this submission, or plan to
tighten existing sections. The course handout states the template but no page
limit.

### This machine still cannot compile

Windows here has no TeX distribution. Tectonic is present but cannot build its
format: `loadhyph-ka.tex` is missing from its cache and both bundle URLs
(`relay.fullyjustified.net`, `data1.fullyjustified.net`) fail to download. To
rebuild locally, install MiKTeX or TeX Live, or paste `report/` and `iclr2024/`
into Overleaf. Until then, treat the committed `main.pdf` as the current build
and re-verify after any change to the fragments.

## Current validation

- The full test suite passed: 66 passed, 2 skipped. Both skips are cross-checks
  waiting for C's shared evaluator.
- The two bibliographies contain 15 entries, with no duplicate keys or missing
  citation keys in the source fragments.
- B's files and the protected shared modules match commit `02080e1`.
- The trainval fit-only check passed and produced no test inference or metrics.

## Changes made after the first assembly

- Related work now reads (i), (ii), (iii), (iv). The fragments were previously
  input in the order (iii), (iv), (i), with the (ii) placeholder last.
- `scripts/paired_stats.py` gained a pooled ablation (d) comparison. Both
  encoders undergo the same intervention, so the six matched differences can be
  pooled: the linear image head gains 2.82 percentage points (BCa 95% CI
  [2.17, 3.48]; paired t p = 0.0006; exact sign-flip p = 0.0312), with 6 of 6
  pairs favouring it. Taken separately the two encoders give p = 0.051 and
  p = 0.027, so pooling is what makes the direction defensible.
- `scripts/paired_stats.py` now regenerates `report/a_discussion_d.tex` during a
  normal run instead of only under `--discussion-d-only`, so the prose cannot go
  stale against the table it cites.

## Integration notes

The report includes A's new paired analysis alongside B's existing discussion
of ablation (c). B's text remains unchanged; B should review its individual
configuration and word-order interpretations against the new paired results
before the final edit. B's retrieval columns need B's local embedding archives:
B should run `scripts/compute_retrieval.py` on the machine that holds them.
