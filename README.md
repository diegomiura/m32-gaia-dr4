# Searching for M32-like compact ellipticals with SDSS and Gaia DR4

This repository reproduces the 26-host search in *A search for M32-like compact elliptical galaxies among SDSS point sources with Gaia DR4*. It includes the archived survey responses, query code, image cutouts, and scripts that generate all four figures and three tables.

The search began with 1,246 SDSS point sources within a projected 150 kpc of 26 galaxies. Of 133 sources that passed the optical cuts, 113 had usable Gaia astrometry. Significant proper motion excluded 111. The two remaining sources are **candidates for spectroscopy**. The other 20 optical sources remain unclassified.

[Candidate catalog](reference/catalogs/candidates.csv) · [Selection counts](reference/catalogs/selection.csv) · [Scan fits](reference/catalogs/all_fits.csv) · [Data sources](docs/data.md)

![Optical selection and Gaia proper-motion statistics for the two candidates and comparison objects](docs/selection.png)

## Candidate images

Each SDSS DR18 cutout spans 38.4″ on a side. The candidate is the point source at the center.

| Field 19 (near UGC 8266) | Field 3 |
| :---: | :---: |
| ![Field 19 candidate centered above the diffuse light of UGC 8266](data/extension/raw/image_1237665128548597774.jpg) | ![Field 3 candidate at the center, with a brighter object to the upper right](data/pilot/raw/image_1237665549969588976.jpg) |
| SDSS `1237665128548597774` | SDSS `1237665549969588976` |

## Reproduce the results

From the repository root, use Python 3.12. The reference run used CPython 3.12.14 on macOS. The package installation needs access to a Python package index or a local wheel cache. The analysis itself runs offline. All inputs are included in Git.

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip check
python reproduce.py
```

A run takes about two minutes on the reference machine. The runner checks the input hashes, creates a temporary workspace, and executes the [38 steps](steps.txt) in order. Each stage runs with assertions enabled and Python network requests blocked. Previous results in `build/` never enter the calculations. The stage logs are in `build/logs/`.

| Product | Generated path | Reference |
| --- | --- | --- |
| Figure 1 · M32 and Coma projections | `build/figures/fig1-distance.pdf` | [PDF](reference/figures/fig1-distance.pdf) |
| Figure 2 · Optical and astrometric selection | `build/figures/fig2-selection.pdf` | [PDF](reference/figures/fig2-selection.pdf) |
| Figure 3 · Imaging and transit fits | `build/figures/fig3-ugc8266.pdf` | [PDF](reference/figures/fig3-ugc8266.pdf) |
| Figure 4 · Scan-angle comparisons | `build/figures/fig4-comparison.pdf` | [PDF](reference/figures/fig4-comparison.pdf) |
| Tables 1–3 · AASTeX data rows | `build/tables/table1.tex`, `table2.tex`, `table3.tex` | [Table bodies](reference/tables.tex) |
| Final catalogs | `build/quality_search/output/` | [Five key CSVs](reference/catalogs/) |

Each PDF also has a PNG version. The figure filenames match the manuscript. The table files contain the rows between and including `\startdata` and `\enddata`. Keep survey identifiers as strings when loading CSVs.

## Check the results

- `python reproduce.py --check` verifies the archived inputs and reference files without scientific Python packages.
- `python reproduce.py` rebuilds the science products, checks the tables and key catalogs, and reports file differences. It also independently recalculates the scan fits and held-out predictions for 895 sources and 67,381 usable transits.
- `python reproduce.py --strict` additionally requires all 150 CSVs and four figure PDFs to match the reference hashes exactly. Numerical libraries, fonts, and PDF renderers can differ across computers.
- `python reproduce.py --check --paper /path/to/overleaf.zip` compares the three table bodies and four figure PDFs with an existing Overleaf project. It expects `main.tex` at the archive root. The full manuscript stays outside the repository.

The [reproduction guide](docs/reproduction.md) maps each paper result to the code and explains the checks and historical selection rules. GitHub Actions runs the analysis on pushes and pull requests.

## Use and citation

The search is exploratory. The two candidates have no confirmed physical association with their proposed hosts. The selection does not establish a completeness limit or a population frequency.

The [MIT license](LICENSE) covers the original software and its documentation. Survey data, literature measurements, images, and other third-party material retain their source terms. For research use, cite the study, the version or Git commit used, and the [relevant archives and publications](docs/data.md).
