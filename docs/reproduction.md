# Reproduction guide

[Return to the setup instructions](../README.md#reproduce-the-results)

## How the analysis is assembled

[reproduce.py](../reproduce.py) checks the stored digests and combines the scripts under `pipeline/` with the inputs under `data/` in a fresh temporary directory. Each [step](../steps.txt) starts in its own Python process. This keeps the original stage-specific imports and relative paths intact. Run the top-level command from the README to get this layout.

| Stage | Purpose | Key products under `build/` |
| --- | --- | --- |
| [Pilot](../pipeline/pilot/run.py) and [controls](../pipeline/pilot/control_checks.py) | Project the Coma sample, select the first 12 hosts, match point sources and check literature controls | `pilot/output/projections.csv`, `pilot/output/field_audit.csv` |
| [Validation](../pipeline/validation/run.py) and [host selection](../pipeline/host_feasibility/check_hosts.py) | Construct comparison samples and identify the 14 additional hosts | `validation/output/ce_window.csv`, `host_feasibility/additional_hosts.csv` |
| [Extension](../pipeline/extension/analyze26.py) and [archive audit](../pipeline/paper_review/audit.py) | Combine 26 fields and check photometry, spectra and source IDs | `extension/output/hosts_26.csv`, `paper_review/output/archive_checks.csv` |
| [M32 model](../pipeline/paper_review/m32_projection.py) and [plot](../pipeline/paper_review/figures.py) | Predict M32's apparent size and brightness for Figure 1 | `paper_review/output/m32_projection.csv` |
| [Local imaging](../pipeline/field19/profiles.py) and [transits](../pipeline/field19/angle.py) | Compare aperture flux ratios and estimate the scan dependence of the field 19 candidate | `field19/output/profiles.csv`, `field19/output/angles.csv` |
| [cEs](../pipeline/ce_scans/analyze.py), [motion rejections](../pipeline/pm_scans/pm_analyze.py) and [spectra](../pipeline/spec_scans/spec_analyze.py) | Fit the comparison light curves and test the scan assignments | `ce_scans/output/published_scans.csv`, `pm_scans/output/rejected_scans.csv`, `spec_scans/output/spectroscopic_scans.csv` |
| [150 kpc search](../pipeline/search150/select150.py) and [field 3](../pipeline/search150/faint_analysis.py) | Recover the parent sample and fit the second candidate | `search150/output/sources.csv`, `search150/output/faint_transits.csv` |
| [Final selection](../pipeline/quality_search/select_samples.py) and [fits](../pipeline/quality_search/fit.py) | Apply the final cuts, include 124 additional fits and calculate comparison counts | `quality_search/output/` |
| [Figures 2 and 4](../pipeline/quality_search/plots_quality.py), [Figure 3](../pipeline/quality_search/candidates_plot.py) and [tables](../pipeline/quality_search/tables.py) | Render the four manuscript figures including the earlier Figure 1, then compare all 28 table rows | `figures/`, `tables/` |

Earlier figures and tables test intermediate analyses. Use the files named in the [top-level results table](../README.md#reproduce-the-results) for the paper.

## Selection history

The [original pilot](../pipeline/pilot/design.md) used a 25–150 kpc annulus, a brighter optical cut, a Gaia magnitude ceiling and an image-fit criterion. No published cE passed the joint pilot requirements. The [validation protocol](../pipeline/validation/protocol.md) and [extension decision](../pipeline/extension/protocol.md) record the transition to the remaining hosts. The [full-aperture search](../pipeline/search150/design.md) and [final eligibility rule](../pipeline/quality_search/design.md) document subsequent changes. Candidate properties were known before the final cuts were adopted.

The final selection extends to 150 kpc and includes observed SDSS PSF magnitudes from 0 through 22.5 in the r band. It has no Gaia G ceiling. The Gaia image fit is a diagnostic. The cumulative counts in Table 1 are 1,246 → 1,207 → 754 → 133 → 120 → 113 → 2 → 2. Thirteen optical sources lack a Gaia match and seven have unreliable astrometry. All 20 remain unclassified.

Read `objID`, `specObjID`, `host_objID`, `source_id` and `transit_id` as text to preserve their digits. In [comparison.csv](../reference/catalogs/comparison.csv), select `magnitude = all` and `method = all G` for Table 3. The two `both_ge` counts refer to fields 19 and 3 separately. The samples overlap. The `cv_positive` diagnostic is checked independently and is absent from the printed table.

## What the tests verify

1. The SHA-256 manifests cover all inputs and comparison files. Code and protocol hashes in the original experiments are preserved. In standard mode the extension can compare four recomputed pilot products with their frozen counterparts if platform rounding changes the bytes. These copies are introduced after the pilot finishes and are used only for validation.
2. The [paper checks](../pipeline/quality_search/check_paper.py) repeat the cuts, cross-match positions at the SDSS epochs and check the candidate measurements, sample membership, and all 48 benchmark comparisons. The table writer computes the three table bodies from the resulting CSVs and compares each cell with the manuscript.
3. The [transit audit](../pipeline/quality_search/check_transits.py) pools seven transit files. It checks unique source and transit pairs, removes the 50 entries missing magnitude and time, and independently computes amplitudes, R² and held-out scores by block deletion. Absolute differences must be below 10⁻⁷ for all three fit statistics.
4. The five final catalogs are compared cell by cell. Categorical fields, integer counts and identifiers must match exactly. Decimal values use absolute and relative tolerances of 10⁻⁸. The runner reports byte differences across [all 150 CSVs](../reference/results.sha256) and four PDFs. Use `--strict` to fail on any such difference.

If a step fails, read its log under `build/logs/`. Results are exported after validation, so a failed run can leave the previous successful output in place. An Astropy unit warning about the archived Gaia FITS electron rate is expected. The field 19 audit compares magnitudes with the CSV records, and the fits use those magnitudes.

The code was developed with OpenAI Codex assistance. The checks test reproducibility of the recorded analysis. Independent scientific validation and spectroscopic confirmation remain outstanding.
