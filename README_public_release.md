# Hearing-loss model analysis code

This source-only release accompanies the manuscript “Routine Clinical Variables Add Little to Self-Reported Hearing for Identifying Audiometric Hearing Loss: A Cross-Survey Prediction Study.” It contains analysis scripts, aggregate outputs, and model metadata; it does not contain individual-level KNHANES or NHANES records.

Obtain survey files from the official Korea Disease Control and Prevention Agency and US Centers for Disease Control and Prevention portals under their data-use terms. Never commit or redistribute survey microdata. See `README.md` for the exact input layout, pinned Python environment, R requirements, and reproduction commands.

## Version 0.2.0

Version 0.2.0 adds the post hoc US-only secondary analysis reported in Table 1: audiometric hearing loss among NHANES 2001–2016 participants aged 40–69 years who reported no hearing difficulty. The new scripts are `work/load_nhanes.py`, `work/run_us_incremental_and_occult.py`, `work/run_subgroup_and_reverse.py`, and `work/run_psu_bootstrap.py`. The analysis is exploratory, was not part of the original hypothesis, and does not establish a clinical decision tool. The primary model results are unchanged from version 0.1.2.

## Current source and archive

GitHub source tag: `v0.2.0`. Persistent Zenodo concept DOI: https://doi.org/10.5281/zenodo.24149658. The version-specific DOI for this release is recorded in `CITATION.cff` and on the Zenodo record.

## License

Code and aggregate outputs are licensed under Creative Commons Attribution 4.0 International (CC BY 4.0). The underlying KNHANES and NHANES source data are not covered by this license and remain subject to agency terms. See `LICENSE`.
