# Quantitative diagnostics and scientific figures — final stage

This directory contains the final eight main and two supplementary scientific figures, with historical filenames retained for code compatibility. The technical evidence ledger records the scope and limitations of the findings.

Run the new checks from the repository root using the pinned Python environment:

```sh
python face_publication_v3/review_checks.py /path/to/source_inputs .
python face_publication_v3/make_figures_v3.py .
```

Both commands were executed for the third draft. The first uses the original processed Roth archive and Wassiliwizky archive, with the earlier audit's RDA reader and aggregate CSVs. The exact conditional distribution uses integer counts, dynamic programming over row patterns, and convolution over events; no participant identifiers or row-level records are exported. All admissible matrices preserve the observed-cell mask and both margins. The result is exact under the additive logistic null and conditional independence, not a causal test. The original MCMC results are preserved. The crossed country bootstrap uses all raters in the original Phase 3 transport analysis, including partially observed records, with the same jointly sampled facial columns across countries and independently sampled raters within country. Its original point estimates are checked against the historical CSV. The seed is fixed and 3,000 draws are saved. The theoretical diagnostics use the published norms under a truncated-normal assumption, standardized-alpha inversion, and classical finite-reference reliability; none establishes Alexander's actual implementation.

`make_figures_v3.py` reuses seven unchanged v2 figures and regenerates Figures 2, 4 and 5. To regenerate those inherited figures first, use the v2 figure script and its documented dependencies. The complete historical pipeline verification is recorded in Phase 6; this revision does not represent an independent clean-machine rerun or an external preregistration. Original input files are not redistributed. 

For the final publication layout, run `python face_publication_v3/make_figures_final.py .` after `make_figures_v3.py`. This regenerates five figures without changing their data. Supplementary figures S1 and S2 are `figures/07_repeat.png` and `figures/08_dating.png`. The publication text is not part of this repository.

### Final typography-standardized publication figures

Regenerate all ten publication figures from the unchanged archived aggregate tables with `python face_publication_v3/make_figures_typography.py .` from the repository root. This is the current publication styling and supersedes the earlier figure-only renderings in `face_publication_v3/figures/`. No numerical results, estimands, source data, or statistical analysis scripts have changed. Earlier generation scripts remain for provenance.
