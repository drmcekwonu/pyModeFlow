# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project uses
[Semantic Versioning](https://semver.org/). Versions are derived from git tags (`vX.Y.Z`).


## [0.1.3] - 2026-12-07

# pyModeFlow v0.1.3 - Current release

### Added
- Added comprehensive DMD test coverage in `tests/test_dmd.py`.
- Added tests for DMD eigenvalue and frequency recovery.
- Added exact and projected DMD validation.
- Added reconstruction and prediction tests.
- Added tests for saving and loading DMD results.
- Added validation and CLI tests.

### Improved
- Standardized the DMD eigenvalue output filename to `DMD_eigs.csv`.

### Testing
- Expanded automated test coverage to include Dynamic Mode Decomposition.


# pyModeFlow v0.1.1 – First Official Release

## Overview

pyModeFlow is a Python package for modal decomposition and flow-field analysis, providing tools for extracting dominant spatial and temporal structures from flow data.

## Features

- Spectral Proper Orthogonal Decomposition (SPOD).
- Snapshot Proper Orthogonal Decomposition (Snapshot POD).
- Dynamic Mode Decomposition (DMD).
- Command-line interfaces for supported decomposition methods.
- Flow-field visualization and data export.
- Support for reproducible computational workflows.

## Installation

```bash
pip install modeflow
```

## Release

Version: 0.1.1

This is the first official stable release of pyModeFlow.

### Improved
- Input validation and error handling.
- SPOD mode saving and replotting functionality.
- Snapshot POD parameter validation.

### Testing
- Automated pytest test suite.
- Verification of SPOD and Snapshot POD workflows.
- CLI save and replot testing.

## [0.1.0] - 2026-12-03

First packaged release. It combines two standalone scripts into one installable package.

### Added
- `snap-pod` / `modeflow.SnapshotPOD`: snapshot POD by the method of snapshots (modes,
  time coefficients, energy ratio, PSD of the coefficients, reconstruction from saved files).
- `spod` / `modeflow.SpectralPOD`: spectral POD with Welch's method following Schmidt & Colonius
  (2020): Hamming/Hann/rectangular windows, window correction, overlap, chi-squared confidence
  bounds, weighted norm, disk-backed Fourier realizations for large data, `replot` of saved modes.
- `dmd` / `modeflow.DMD`: Dynamic Mode Decomposition (DMD) of Experimental velocity-field and Image 
   (Qualitative) data. (DMD modes, time dynamics, DMD spectra, growth/decay rate and reconstructed data). 
   A steady (background / mean-flow) component appears as a mode with omega ~ 0. 
   Algorithm (exact DMD; the hand-written notes, Tu et al. 2014, Brunton & Kutz, PyDMD).
- Shared data convention: `[N, Nt]` matrices (`N = nx*ny`) in `.npz`/`.mat` files, flatten order
  `C` or `F`, case-insensitive variable names, MATLAB v7.3 files through the optional `mat73` extra.
- `modeflow.synthetic`: synthetic PIV-like data with a known answer, used by the tests and examples.
- Test suite, GitHub Actions (CI and PyPI release), documentation, `CITATION.cff`.

### Notes
- The class of the `snap_pod.py` script was named `SnapshotPOD` so that it cannot be confused with 
*spectral* POD, which is `SpectralPOD` (alias `SPOD`).
- `snap-pod`, `spod` and `dmd` keeps `--order C` as its default flatten order.


## Quality Assurance

- Project cleaned and rebuilt.
- Automated test suite executed.
- Core functionality and command-line workflows tested.


## [Unreleased]

### Planned
- See [docs/roadmap.md](docs/roadmap.md).

