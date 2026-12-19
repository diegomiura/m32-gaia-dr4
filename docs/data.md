# Data sources and provenance

The starting point is the frozen survey snapshot and the small literature tables used for the 26-host paper. The [input manifest](../data/SHA256SUMS) covers 1,952 files. These include 633 JSON records for archive requests and provenance. The snapshot is about 84 MB before Git compression.

## Trace a measurement

For an example, follow the candidate near UGC 8266 from its [Gaia request](../data/field19/raw/epdata.csv.json) to the [epoch measurements](../data/field19/raw/epdata.csv), [scan-angle fit](../pipeline/field19/angle.py), and [two-candidate plot](../pipeline/quality_search/candidates_plot.py). The image in Figure 3 uses the [Pan-STARRS1 i-band request](../data/field19/raw/ps1_i.fits.json) and the FITS file beside it.

The request records store URLs and query parameters or a fully encoded request, along with response digests and retrieval metadata. Some Gaia DataLink batches have one JSON record for several source files. For example, [batch 00](../data/quality_search/raw/batch_00.json) records the requested IDs and a digest for each extracted light curve. Match by the full decimal identifier.

| Data | Snapshot and query code |
| --- | --- |
| SDSS DR18 photometry, spectra, field geometry and Gaia DR4 astrometry | [Pilot inputs](../data/pilot/raw/), [archive client](../pipeline/pilot/archive.py), [field queries](../pipeline/pilot/fields.py), [validation](../pipeline/validation/collect.py), [host extension](../pipeline/extension/collect.py) |
| Published compact ellipticals and original comparison fields | [VizieR and survey extracts](../data/pilot/raw/reference/), [reference checks](../pipeline/pilot/control_checks.py) |
| DESI DR1, Legacy Surveys, Pan-STARRS1, MAST and NED | [Pilot follow-up](../pipeline/pilot/review.py), [archive checks](../pipeline/paper_review/ancillary.py), [local measurements](../data/field19/raw/), [image requests](../pipeline/field19/fetch.py) |
| Gaia DataLink epoch photometry and commanded scanning law | [Known cEs](../pipeline/ce_scans/fetch.py), [motion rejections](../pipeline/pm_scans/pm_fetch.py), [spectroscopic controls](../pipeline/spec_scans/spec_fetch.py), [inner fields](../pipeline/search150/get_inner.py), [field 3](../pipeline/search150/get_faint.py), [additional sources](../pipeline/quality_search/retrieve.py) |

## Literature inputs

- [Coma sample](../data/pilot/coma.csv) uses positions, absolute magnitudes and half-light radii transcribed from Sharonova et al. (2025), Table 1.
- [VizieR Table S1](../data/pilot/raw/reference/ce2015_vizier.tsv) contains the Chilingarian & Zolotukhin (2015) catalog. The [provenance record](../data/pilot/raw/reference/ce2015_vizier.tsv.provenance.json) gives the original request.
- [Hubble controls](../data/pilot/chilingarian09.csv) draw on Chilingarian et al. (2009), Tables S1 and S2. [Additional controls](../data/pilot/extra_sizes.txt) include the Ferré-Mateu et al. (2018) and AIMSS comparison subsets.
- [Isolated active cEs](../data/validation/rey21.csv) use the four positions and redshifts in Rey et al. (2021), Table 1.

Reproduction starts with these transcriptions and the recorded archive responses. The query clients document collection and support individual follow-up requests. A fresh survey download can change with the archive and is outside the offline run. Run any new collection in a separate working copy so that the published snapshot remains verifiable.

## Credit and reuse

The study used ESA/Gaia and the Gaia Data Processing and Analysis Consortium, SDSS and its participating institutions, DESI, the Legacy Surveys, Pan-STARRS1, CDS VizieR, NSF NOIRLab Astro Data Lab, STScI's MAST and the Hubble Legacy Archive, and NASA/IPAC NED. Consult the [study bibliography](../reference/references.bib) and the individual archive records for attribution. The software license does not grant new rights to these data, the underlying images, or third-party publications.
