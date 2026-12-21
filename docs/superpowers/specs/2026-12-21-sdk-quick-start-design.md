# SDK quick start and README refresh: design

**Request (author, 2026-12-21):** update the README with every new feature (cite and explain), link all notebooks,
create `sdk_quick_start.md` (code for every service, context, theory in LaTeX, figures from the notebooks saved in
`docs/img/`), link it from the README without removing the existing quick-start samples, and update the LLM-oriented
docs.

## Approaches

1. Hand-written page, no checks. Cheapest, but samples drift from the API.
2. **Page whose code blocks run in a test** (chosen): the samples cannot rot; costs about 5 s of test time on the seed data.
3. Generate the page from the notebooks. Duplicates the notebooks and loses the explanations.

## Decisions (defaults, author away)

- `sdk_quick_start.md` at the repository root, next to the README. One section per feature area, in the order a project
  meets them; context, theory, code, figure.
- Figures: 23 plotly figures from notebooks 10-16 rendered to PNG by `scripts/export_doc_figures.py` through a headless
  Chrome/Edge (no kaleido dependency). The author's existing images in `docs/img/` are reused, never modified.
- Samples use the shipped seed data where it is long enough; the slow rules (trend, HMM, harmonic seasonal) use short
  generated series, said so in the text.
- README keeps its quick-start code; it gains a "What's new" section and links.

## Non-goals

No new library code (one warning fix in `universe.py`), no new dependency, no rendering of the page to HTML.
