# Python API

```python
from modeflow import SnapshotPOD, SpectralPOD, DMD          # SPOD is an alias of SpectralPOD
```

Every command line option has a keyword argument of the same name. Calling `.compute()` runs the
analysis and fills the attributes below; `.fit()` also plots and, with `save_results=True`, writes files.

## `SnapshotPOD(source, dt, component="U", num_modes=4, energy=0.99, order="F", dim=None, ...)`

| attribute | shape | meaning |
| --- | --- | --- |
| `modes` | `(K, N)` | spatial modes (rows), orthonormal |
| `coeffs` | `(K, Nt)` | time coefficients |
| `s`, `energy_ratio` | `(k,)` | singular values, cumulative energy |
| `r` | int | optimal rank for `energy` |
| `mean` | `(N,)` | temporal mean |

Static helpers: `SnapshotPOD.reconstruct_from_files(...)`, `SnapshotPOD.plot_all_modes(...)`.

## `SpectralPOD(source, dt, component="U", nfft=None, novlp=None, window="hamming", ddof=1, ...)`

| attribute | shape | meaning |
| --- | --- | --- |
| `freq` | `(n_freq,)` | frequencies [Hz] |
| `lam`, `lam_lo`, `lam_hi` | `(n_freq, N_blk)` | eigenvalues and confidence bounds |
| `modes` | `(n_freq, N, n_modes)` | complex SPOD modes |
| `nfft`, `novlp`, `nblk`, `a_w`, `window` | | Welch parameters actually used |

Static helper: `SpectralPOD.replot(spod_dir, freqs, ...)`.


## `DMD(source, dt, component="U", rank=4, method="exact", order="C", dim=None, ...)`

| attribute | shape | meaning |
| --- | --- | --- |
| `modes` | `(N, r)` | spatial modes (rows) |
| `dynamics` | `(r, Nt + predict)` | DMD dynamics = b * exp(omega * t) |
| `spectra` | `DMD eigs` | DMD eigenvalues (lambda plane), DMD omega (omega plane) |
| `growth_rate`, `frequency` | `[1/s]`, `[Hz]` | Re(omega) and frequency Im(omega)/(2 pi) |
| `method` | `exact` or `projected` | `(phi = X2*Vr*Sr^-1*W)` or `(phi = Ur*W)` |

Static helpers: `DMD.reconstruct_from_files(...)`.


## Synthetic data

```python
from modeflow.synthetic import synthetic_piv
d = synthetic_piv(nx=60, ny=40, nt=5001, dt=0.002)      # d["U"] is [N, Nt]; d["tones"], d["phi"] are the truth
```
