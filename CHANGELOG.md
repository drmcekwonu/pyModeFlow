# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project uses
[Semantic Versioning](https://semver.org/). Versions are derived from git tags (`vX.Y.Z`).

## [Unreleased]

### Planned
- See [docs/roadmap.md](docs/roadmap.md).

## [0.1.0] - 2026-12-02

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
