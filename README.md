# Plant Climate Blindspots Analysis Code

This repository contains the analysis scripts for the study:

**Scale-dependent blindspot screening reveals global mismatches in plant climate exposure, sampling and protection**

The scripts process public plant occurrence data, climate layers, protected-area coverage and ecological context layers to build a global grid-based screening analysis of documented richness, residual sampling gaps, climate exposure and protection mismatch.

## Included Code

```text
scripts/
  gbif_zip_to_parquet.py
  gbif_zip_to_grid_metrics_stream.py
  build_taxon_grid_metrics.py
  build_worldclim_exposure_1deg.py
  run_cmip6_manifest_exposures.py
  build_cmip6_ensemble_exposure.py
  build_climate_blindspots.py
  run_ensemble_blindspots.py
  summarize_cross_taxon_ensemble.py
  build_global_vascular_mismatch_scores.py
  audit_global_top_mismatch_coordinate_artifacts.py
  compare_original_vs_rounded_filtered_global.py
  build_ecoregion_biome_overlay_rounded_filtered.py
  build_daru_undetected_1deg.py
  build_global_vascular_grid_rounded_filter.py
  recompute_global_mismatch_rounded_filter.py
  build_global_vascular_grid_halfdeg_rounded_filter.py
  score_global_mismatch_halfdeg_sensitivity.py
  region_labels.py

data_manifest/
  cmip6_5gcm_manifest.csv
```

## Data Sources

All primary inputs are public third-party datasets. Large raw inputs are not redistributed here.

- GBIF occurrence downloads: formal download DOIs are listed in the associated publication.
- WorldClim v2.1 current bioclimatic layers: https://www.worldclim.org/data/worldclim21.html
- WorldClim CMIP6 future bioclimatic layers: https://www.worldclim.org/data/cmip6/cmip6climate.html
- World Database on Protected Areas (WDPA): https://www.protectedplanet.net/
- RESOLVE Ecoregions2017: https://ecoregions2017.appspot.com/
- Natural Earth land vectors: https://www.naturalearthdata.com/
- Daru 2024 plant-richness rasters: https://doi.org/10.5061/dryad.5x69p8d9w

## Setup

Use Python 3.10 or newer.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

On Windows PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Copy the configuration template and edit paths for your local or server environment:

```bash
cp config.example.json config.json
```

`config.json` is ignored by Git because it contains local paths.

## Typical Analysis Order

The exact commands depend on where raw GBIF archives and environmental layers are stored. A typical workflow is:

1. Convert GBIF downloads to filtered Parquet or directly stream them to grid metrics.
2. Aggregate filtered records to 1-degree taxon grid metrics.
3. Build WorldClim current/future climate-exposure grids.
4. Build five-GCM ensemble exposure layers from `data_manifest/cmip6_5gcm_manifest.csv`.
5. Join occurrence metrics, climate exposure and WDPA protected-area coverage.
6. Classify taxon-level binary candidate blindspots.
7. Compute global vascular-plant continuous mismatch scores.
8. Run coordinate-artifact audits and rounded-filtered cloud reruns for the global layer.
9. Overlay top mismatch cells with RESOLVE ecoregions and biome context.
10. Build cross-taxon summary tables and Daru-style benchmark inputs.

Example commands:

```bash
python scripts/gbif_zip_to_parquet.py --taxon-label orchidaceae --zip path/to/gbif.zip
python scripts/build_taxon_grid_metrics.py --taxon-label orchidaceae --parquet path/to/clean.parquet
python scripts/run_cmip6_manifest_exposures.py
python scripts/build_cmip6_ensemble_exposure.py
python scripts/run_ensemble_blindspots.py --taxon-label orchidaceae
python scripts/build_global_vascular_mismatch_scores.py
python scripts/build_ecoregion_biome_overlay_rounded_filtered.py
```

For very large global vascular-plant downloads, use the rounded-filter grid scripts on a high-memory server. These scripts stream the raw GBIF zip, remove suspicious rounded-coordinate clusters and recompute rounded-filtered mismatch scores.

## Notes On Interpretation

The outputs are screening layers for documented richness, relative sampling intensity, projected climate exposure and protected-area mismatch. They should not be interpreted as estimates of true plant richness, survey completeness or protected-area management effectiveness.
