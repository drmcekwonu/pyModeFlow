# pyModeFlow

[![CI](https://github.com/drmcekwonu/pyModeFlow/actions/workflows/ci.yml/badge.svg)](https://github.com/mcekwonu/pyModeFlow/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/pypi/v/pyModeFlow.svg)](https://pypi.org/project/pyModeFlow/)
[![Python](https://img.shields.io/pypi/pyversions/pyModeFlow.svg)](https://pypi.org/project/pyModeFlow/)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
<!-- [![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24769536.svg)](https://doi.org/10.5281/zenodo.24769536)  -->

Framework for Modal decompositions of **time-resolved experimental and schlieren data** (u, v or w snapshots), as a Python package
with command line tools:

| Tool | Class | What it does |
| --- | --- | --- |
| `snap-pod` | `modeflow.SnapshotPOD` | Snapshot POD by the method of snapshots: spatial modes, time coefficients, energy ratio, PSD of the coefficients, reconstruction |
| `spod` | `modeflow.SpectralPOD` | Spectral POD with Welch's method after [Schmidt & Colonius (2020)](https://doi.org/10.2514/1.J058809): SPOD energy spectrum with confidence bounds, modes at every frequency |
| `dmd` | `modeflow.DMD` | Dynamic Mode Decomposition (DMD) of Experimental velocity-field and Image (Qualitative) data: DMD modes, time dynamics, DMD spectra, growth/decay rate and reconstructed data | Algorithm (exact DMD; the hand-written notes, Tu et al. 2014, Brunton & Kutz, PyDMD): A steady (background/mean-flow) component appears as a mode with omega ~ 0. [Brunton & Kutz (2020)](https://doi.org/10.2514/1.J058809): 

Both tools read the same files, write 2D modes as `(nx, ny)` images and arrays, show `tqdm`
progress bars, and are tested against independent references (SciPy's Welch estimator, an explicit
cross-spectral-density eigendecomposition, data with a known answer).

## Installation

```bash
pip install pymodeflow                 # from PyPI
pip install "pymodeflow[mat73]"        # + MATLAB v7.3 (.mat, HDF5) support
pip install git+https://github.com/drmcekwonu/pyModeFlow.git   # latest development version
```

Python >= 3.9; depends on NumPy, SciPy, Matplotlib and tqdm.

## Input data

A `.npz` or `.mat` file with the velocity components `U`, `V`, `W` (and/or `Vmag`; names are
case-insensitive) and, optionally, `dim = [nx, ny]`. Each component is a matrix

```
X  with shape  [N, Nt]      N = nx * ny  flattened grid points (rows)
                            Nt           time snapshots, dt apart (columns)
```

so `X[:, k]` is the field at snapshot `k` flattened in **C order** (row-major, NumPy
`field.reshape(-1)`) or **F order** (column-major, MATLAB `U(:)`, `--order F`). `dim` and the order
are only used to fold modes back into 2D images. Details: [docs/data-format.md](docs/data-format.md).

```python
import numpy as np
np.savez("piv_data.npz", U=U.reshape(nx * ny, nt), dim=[nx, ny])       # U has shape (nx, ny, nt)
```

> **Note on defaults.** `--order` defaults to `C` in `snap-pod`, `dmd` and `spod`; you can pass it
> explicitly as `F` when you data is saved using MATLAB's .mat.

## Quick start

No data yet? Generate a synthetic set with known tones (5 Hz and 12 Hz):

```bash
python -m modeflow.synthetic synthetic_data.npz            # U: [2400, 5001], dt = 0.002 s

python3 -m snap-pod save -i synthetic_data.npz -c U -t 0.002 -o results --order C
python3 -m spod     save -i synthetic_data.npz -c U -t 0.002 -o results --nfft 256
python3 -m dmd      save -i synthetic_data.npz -c U -t 0.002 -o results --order F
```

Results go to `<output-dir>/<input-file-stem>_<YYYYMMDD>/<component>`, for example
`results/synthetic_data_20261202/U/`, so runs for different components never overwrite each other.

### snap-pod

```bash
python3 -m snap-pod save    -i piv_data.npz -c U -t 0.001 -o results -m 6                  # compute and write everything
python3 -m snap-pod preview -i piv_data.npz -c V -t 0.001                                  # show figures, write nothing
python3 -m snap-pod replot  -p results/piv_data_20261202/U/POD_modes.npy -m 4 -o figure
python3 -m snap-pod reconstruct -p results/piv_data_20261202/U/POD_modes.npy -r 10         # rebuild the data with 10 modes
```

Writes `POD_modes.npy` `[N, K]`, `POD_coefficients.npy` `[K, Nt]`, `POD_mean.npy`, `eigs_result.csv`,
`psd_result_mode_<i>.csv`, one image per mode, the energy and PSD figures.

### spod

```bash
python3 -m spod save    -i piv_data.npz -c U -t 0.001 -o results --nfft 512      # 50 % overlap, Hamming window
python3 -m spod preview -i piv_data.npz -c U -t 0.001 --nfft 256 --window hann
python3 -m spod replot  -p results/piv_data_20261202/U --freqs 1.59 0.238 -m 2 -o modes_selected
```

Writes `SPOD_spectrum.png` (energy of every mode, PSD, 99 % confidence bounds), `SPOD_low_rank.png`
(`lambda_1 / sum(lambda)` with the peak frequencies, `f_max` and `f_s`), one `SPOD_mode<k>_f<f>Hz.png`
per mode, `SPOD_modes.npy` `[n_freq, N, n_modes]`, `SPOD_spectrum.csv/.npz`. Choose `--nfft`, `--novlp`
and the window with the trade-offs of the paper in mind: [docs/spod.md](docs/spod.md).

### dmd

```bash
python3 dmd.py save -i piv_data.npz -c U -o ./results -t 0.002 -r 20
python3 dmd.py save -i piv_data.mat -c W -o ./results -t 0.002 --order F --predict 100
python3 dmd.py preview -i piv_data.npz -c V -t 0.002 -r 10 --dim 120 80
python3 dmd.py reconstruct -p ./results/piv_data_20261128/U -r 4
python3 dmd.py reconstruct -p ./results/piv_data_20261128/U --fmin 4.5 --fmax 5.5 --predict 50
python3 dmd.py reconstruct -p ./results/piv_data_20261128/U --part background
```

Writes DMD modes in `DMD_modes.npy` `[N, r]` and saves `DMD_mode_<i>.png` `(2D, shape (nx, ny))`, 
Dynamics `DMD_dynamics.npy` `(b * exp(omega * t)` and saves `DMD_dynamics.png`, 
DMD spectra `DMD_eigenvalues.png` `(lambda plane)` and `DMD_omega.png` `(omega plane)` and `DMD_spectrum.png`  (amplitude vs frequency)`
Growth/decay rate `Re(omega) [1/s] and frequency Im(omega)/(2 pi) [Hz]` in `DMD_eigenvalues.csv` and `DMD_spectrum.npz`
Reconstructed data in `DMD_reconstructed.npy [N, Nt (+ predicted)]`: [docs/dmd.md](docs/dmd.md). 


### Python API

```python
from modeflow import SnapshotPOD, SpectralPOD, DMD

pod = SnapshotPOD("piv_data.npz", dt=1e-3, component="U", num_modes=6, order="C")
pod.compute()                      # pod.modes, pod.coeffs, pod.s, pod.r (optimal rank)

spod = SpectralPOD("piv_data.npz", dt=1e-3, nfft=512, num_modes=4, order="C")
spod.compute()                     # spod.freq, spod.lam (n_freq, N_blk), spod.modes (n_freq, N, n_modes)

dmd = DMD("piv_data.npz", dt=1e-3, component="U", rank=6, order="C")
dmd.compute()                      # dmd.modes, dmd.dynamics, dmd.growth-rate
```

See [docs/api.md](docs/api.md) and `examples/quickstart.py`.

## Citing

If `pyModeFlow` contributes to a publication, please cite the software (GitHub shows a *Cite this
repository* button from [`CITATION.cff`](CITATION.cff); a Zenodo DOI is minted for every release) **and**
the papers that describe the methods:

```bibtex
@software{pyModeFlow,
  author  = {Ekwonu, Michael Chukwuemeka},
  title   = {pyModeFlow: pyModeFlow: Snapshot Proper Orthogonal Decompostion (snapPOD), Spectral Proper Orthogonal Decomposition (SPOD) and Dynamic Mode Decomposition (DMD) of time-resolved experimental and schlieren image data},
  year    = {2026},
  version = {0.1.0},
  url     = {https://github.com/drmcekwonu/pyModeFlow}
}

@article{SchmidtColonius2020,
  author  = {Schmidt, Oliver T. and Colonius, Tim},
  title   = {Guide to Spectral Proper Orthogonal Decomposition},
  journal = {AIAA Journal},
  volume  = {58}, number = {3}, pages = {1023--1033}, year = {2020},
  doi     = {10.2514/1.J058809}
}
```

Related references (Welch 1967, Towne et al. 2018, Sirovich 1987) are listed in
[docs/citing.md](docs/citing.md).

## Development, releases and roadmap

- Contributing and tests: [CONTRIBUTING.md](CONTRIBUTING.md) (`pip install -e ".[dev]"`, `pytest`)
- Versions come from git tags (`v0.2.0`); how to release: [docs/releasing.md](docs/releasing.md)
- Changes: [CHANGELOG.md](CHANGELOG.md); ideas for future development: [docs/roadmap.md](docs/roadmap.md)

## License

MIT, see [LICENSE](LICENSE).
