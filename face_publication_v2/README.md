# Quantitative diagnostics and scientific figures — stage 2

This directory contains numerical diagnostics and revised scientific figures. Original analysis files and historical figures remain available for computational provenance. Source acquisition and methods are documented in the root README, source manifest and phase-specific READMEs.

To generate the ten revised figures and summary-statistics diagnostics from the archived outputs, run from the repository root with the pinned Python environment:

```
python face_publication_v2/make_figures_v2.py .
python face_publication_v2/summary_diagnostics.py
```

The first command copies five historical figures and generates five updated or new figures from saved CSVs. The second independently calculates the ICC orientation intervals, approximate conservative acceptance interval, t-test probability, theoretical external-selection reduction and coefficient ratios. These commands have been executed successfully. The historical analysis rerun is documented in `face_phase6/reproduction_comparison.csv`; the full convenience wrapper and installation on an independent machine have not been tested end to end. Run the wrapper into a private fresh work directory and generate revised figures separately after the historical and Phase 6 results are reproduced. Do not publish the work directory containing raw inputs.

The manuscript was prepared iteratively with AI assistance and human direction. This is exploratory secondary analysis, not externally preregistered research. The reviewer-driven Phase 6 checks use the same underlying data and should not be described as independent replications. The simulation and split intervals are diagnostic; crossed resampling is conditional on the stimulus collections. Prior familiarity and Alexander’s original ICC code remain unavailable. The source datasets are not redistributed.
