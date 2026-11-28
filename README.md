# Shared Standards, Private Tastes — reproducibility materials

This repository contains the computational materials for reproducing the secondary analyses and scientific figures. It does not contain the article, previous manuscript drafts or supplementary article text. Original participant-level source data and photographs are not redistributed. The research is exploratory and not externally preregistered. Computational reproducibility is not independent scientific validation.

## Repository layout

- `face_phase2/`: London and Lee analyses, protocol and sensitivity tests.
- `face_phase3/`: multidataset validation and provenance audits.
- `face_phase4/`: Kramer repeated-rating and Roth dating analyses.
- `face_phase5/`: Roth linkage verification and bilateral models.
- `face_audit/`: robustness checks.
- `face_phase6/`: external-selection calibration, lower-tail models, crossed uncertainty, dating null-model tests and historical verification logs.
- `face_publication/`: source manifest, pinned dependencies, original aggregate figure inputs, figure-generation code and historical figures.
- `face_publication_v2/`: second-stage figure code and quantitative diagnostics.
- `face_publication_v3/`: final figure code, exact conditional test, crossed-country bootstrap, diagnostics, figures and technical evidence ledger.

Historical figures remain because later figure scripts copy unchanged figures from earlier directories and the original reproduction comparison checks them. The latest eight main and two supplementary scientific figures are in `face_publication_v3/figures/`.

## Source data and execution

For a fresh work directory, install the pinned dependencies and run `python run_all.py --data-dir /path/to/inputs --work-dir /path/to/empty/work`. The wrapper covers the historical and Phase 6 stages; use `--historical-only` for the nine historical commands. The underlying commands were executed during verification, but the convenience wrapper itself has not been separately tested end to end. Keep the work directory private because it contains the source archives. The six required source files and SHA-256 hashes are in `face_publication/source_manifest.csv`.

### Manual historical execution

Extract the archive into one folder. Obtain the six original source files listed in `face_publication/source_manifest.csv` and place them in the repository root with exactly the listed names. The manifest records hashes of the supplied files; differently packaged source files may need to be unpacked or renamed. Do not commit these archives to a public repository. The Roth processed ZIP can be extracted from the complete Roth Dataverse archive. The nested GAP archive can be extracted from the Wassiliwizky archive; it is not the full harmonized dataset.

Use Python 3. Install dependencies in a virtual environment: `python -m pip install -r face_publication/requirements.txt`. Run the commands from the repository root. The scripts use fixed seeds and write outputs in their phase directories. Existing numerical outputs are included so the charts can be generated without re-running the raw data pipeline.

```sh
python face_phase2/analyze.py .
python face_phase2/sensitivity.py .
# Prepare the Phase 3 nested data directory (required only for Phase 3):
python -c "import zipfile,io; z=zipfile.ZipFile('98vrd-osfstorage-archive(1).zip'); zipfile.ZipFile(io.BytesIO(z.read('GAP_harmonize.zip'))).extractall('face_phase3')"
python face_phase3/analyze.py
python face_phase3/supplementary.py
python face_phase4/analyze.py . face_phase4
python face_phase5/verify_roth.py doi-10.34894-awszsb.zip face_phase5
python face_audit/audit.py .
python face_audit/bilateral.py .
python face_publication/make_figures.py .
```

If using an alternate source archive name, update paths or retain the exact input names. The phase-specific README files give additional design, output and interpretation details. The historical verification is documented in `face_phase6/reproduction_comparison.csv` and the associated logs. All nine historical commands completed in the pinned installed environment; a separate clean-machine installation has not been performed.

## Phase 6 and final analyses

Follow `face_phase6/README.md` for the calibration, bootstrap and dating simulations. After the underlying results are generated, run the following from the repository root (or the reproduced work tree containing the required scripts and data):

```sh
python face_publication_v2/summary_diagnostics.py
python face_publication_v2/make_figures_v2.py .
python face_publication_v3/review_checks.py /path/to/source_inputs .
python face_publication_v3/make_figures_v3.py .
python face_publication_v3/make_figures_final.py .
```

The focused commands were executed successfully in the previous analysis stages. See the version-specific READMEs for details. The wrapper does not automatically run the v2 and v3 commands; when using a fresh work tree, copy those two directories from the repository into that tree first. The supplied aggregate outputs also support figure regeneration without the raw data.

## Verification and interpretation

During Phase 6, all six source hashes matched. All nine historical commands succeeded in a fresh directory with the pinned installed environment; 78 of 79 regenerated CSV/PNG files were byte-identical, and one matched within floating-point tolerance. All eight original figures reproduced exactly. The unchanged source manifest was the additional file in the comparison. The final focused analyses were executed separately. The complete portable workflow has not been independently tested on another machine.

The technical evidence ledger in `face_publication_v3/claim_ledger.md` links findings to the corresponding numerical outputs and records interpretive limitations. The original Alexander ICC implementation remains unverified. Conditional split quantiles and simulation ranges are not population confidence intervals. Source datasets remain subject to their original licenses and terms. Do not redistribute them without checking the relevant permissions.

## Publication figure layout

The final figure-polishing script regenerates five figures from the unchanged aggregate CSVs; the other five are unchanged. Figure S1 is `07_repeat.png`, and Figure S2 is `08_dating.png`, both under `face_publication_v3/figures/`. Run the polishing script after the historical figure scripts to retain the publication layouts. No numerical results were modified.

### Final typography-standardized publication figures

Regenerate all ten publication figures from the unchanged archived aggregate tables with `python face_publication_v3/make_figures_typography.py .` from the repository root. This is the current publication styling and supersedes the earlier figure-only renderings in `face_publication_v3/figures/`. No numerical results, estimands, source data, or statistical analysis scripts have changed. Earlier generation scripts remain for provenance.
