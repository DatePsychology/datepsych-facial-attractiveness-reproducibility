# Facial-attractiveness investigation, Phase 2

Independent exploratory secondary-data analysis. No source photographs or individual-level records are redistributed. The two required original ZIPs are `5047666.zip` (DeBruine & Jones, Face Research Lab London Set, doi:10.6084/m9.figshare.5047666) and `xuz9r-osfstorage-archive(1).zip` (Lee et al., doi:10.1038/s41598-025-86974-0; OSF xuz9r). Obtain them from their repositories and retain the file names, or edit the path constants. Python 3 with numpy, pandas, scipy, statsmodels is required. Run:

```
python analyze.py /path/to/input_archives
python sensitivity.py /path/to/input_archives
```

The scripts write output files alongside themselves. The protocol was internally recorded before this phase's outcomes were computed, not formally preregistered. `sensitivity.py` contains explicitly post-protocol exploratory checks. The direct raw-alpha identity was verified for all matrix orientations. Negative ICC/variance estimates are not clipped. Bootstrap percentile intervals are approximate conditional on empirical resampling of faces and raters; split-simulation quantiles are not confidence intervals. Undefined correlations from constant panels are omitted from correlation summaries, but not absolute errors. Female/male labels are the original rater/target sex categories; preferred romantic partner sex is not identical to sexual orientation. `face_index` in face_gaps is zero-based within the ordered target list, not a public identity identifier. The upper-tail rank indicator uses average ranks for ties and threshold 0.9*n+0.5; ties can prevent exactly 10% of ratings from counting as top-decile. Quintile ranking uses deterministic column-order tie breaks. Lee shape analysis uses exported metrics, within-target standardization, and approximate winsorization of asymmetry (upper cap of 3 on original standardized metric); it is not a literal reproduction of the published mixed model. Morphology inference conditions on observed rater panel means, uses face-level HC3, and is exploratory. No claim of population representativeness, stable private taste, actual dating outcomes, or identification of Alexander's original code error.

Outputs:
- `icc.csv`: two-way absolute agreement and consistency ICCs, both matrix orientations, variance components, bootstrap intervals for correct single absolute-agreement ICC.
- `sex.csv`, `face_gaps.csv`: same-target mean differences and face-level contrasts.
- `panels_*`: held-out consensus prediction, with simulation draws and summaries.
- `individual_prediction_*`: held-out individual rating prediction against constant reference baseline.
- `range_*`: restricted versus broad face sets, equal-size random control; sensitivity includes exact 3–4 reference rating band and reversed orientations.
- `tail_*`: independently ranked lower-tail faces, rating category prevalence and heterogeneity.
- `morphology.csv`: exploratory face-level regressions.

The Wassiliwizky et al. 2026 paper and supplement are used as published benchmarks, not reanalyzed. The paper identifies OSF 98vrd as the location of raw data/code. Its London Set entry overlaps the current study. The original Alexander CFD data and code were not supplied; the published ICC algebra is diagnostic but does not establish an actual transposition.
