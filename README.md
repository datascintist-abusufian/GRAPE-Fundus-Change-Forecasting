# GRAPE matched fundus forecasting benchmark

This repository contains an internal benchmark of the added forecasting information in full colour fundus photographs and optic nerve head crops when three earlier visual fields are already available. The main cohort contains 163 eyes from 91 patients and 59 retained Octopus G1 locations. Both eyes stay in the same patient fold.

## Versioned benchmark source

The `v2026.12.07-benchmark` release identifies the expanded forecasting scripts and available aggregate tables. See [REPRODUCING_BENCHMARK.md](REPRODUCING_BENCHMARK.md) for input acquisition, execution order, software information and artifact scope. [BENCHMARK_SOURCE_SHA256.csv](BENCHMARK_SOURCE_SHA256.csv) records the source and table checksums. [verify_benchmark_release.py](verify_benchmark_release.py) verifies this manifest without fitting a model.

The matched comparisons use persistence, perimetry and shared metadata, perimetry plus all 1,024 full-photograph RETFound features, and perimetry plus all 1,024 crop features. Unrestricted ridge and histogram-gradient-boosted residual forecasts supplement the older restricted gate. Separate analyses cover preprocessing, concurrent photographs, below-range histories, a censored likelihood, longer horizons and 100 complete nonlinear patient-resampled nested refits.

The image selectors selected persistence in the original nonlinear evaluation. Supplying image features therefore did not imply a learned image correction. The original nonlinear perimetry advantage was sensitive to patient resampling and retuning. These results do not establish clinical progression detection, clinical equivalence or external forecasting validity.

## Data sources

Obtain the original GRAPE data from the authors' [Figshare collection, version 1](https://doi.org/10.6084/m9.figshare.c.6406319.v1). Cite [Huang et al., Scientific Data 2023](https://doi.org/10.1038/s41597-023-02424-4). Raw photographs and the RETFound weights are not redistributed in this source release. Respect their original terms. The scripts pin the [RETFound checkpoint](https://huggingface.co/bitfount/RETFound_MAE/tree/0f81b6df4222edacc026f9fab2aa81bc71ebb1cf), its weight hash and preprocessing.

## Earlier longitudinal work

The [earlier README](LEGACY_README.md) and original files preserve the history of the longitudinal contour experiment. The full manuscript and original contour study remain preserved for a separately assessed registration replacement. The current short forecasting benchmark does not use that contour pipeline, and the two-pair AI grading pilot is excluded. The registration comparisons did not establish a validated structural-change measurement method. Earlier maps, registration controls and AI outputs must not be treated as independent clinical validation.

The existing repository licence remains unchanged. A versioned GitHub source archive identifies this release; no Zenodo DOI is claimed.
