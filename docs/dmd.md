# dmd: Dynamic Mode Decomposition

Implements **Dynamic Mode Decomposition (DMD)** for time-resolved experimental velocity-field and
qualitative image data. The implementation provides exact DMD by default and projected DMD as an
alternative. It computes spatial modes, time dynamics, eigenvalues, growth/decay rates, frequencies
and data reconstructions.

The implementation follows the exact-DMD formulation described by Tu et al. (2014), with the
projected modes of Schmid (2010) available through `--method projected`.

## Input data

DMD reads a `.npz` or `.mat` file containing one or more velocity components:

- `U`, `V`, `W` and/or `Vmag`: numerical matrices with shape `[N, Nt]`.
- `dim` (optional): spatial grid dimensions `[nx, ny]`, where `N = nx * ny`.

Here, `N` is the number of flattened spatial grid points and `Nt` is the number of time instances.
Each column `X[:, k]` is one spatial snapshot. At least three time instances are required.

The input matrix must therefore be arranged as:

```text
X.shape = (N, Nt)
          |   |
          |   +-- time instances (columns)
          +------ flattened spatial grid points (rows)
```

Each spatial field is flattened in NumPy C order (row-major) by default. For data flattened in
MATLAB column-major order, use `--order F`. The grid dimensions and flattening order are used to
reshape modes into two-dimensional images. If no grid dimensions are available, modes are plotted
as one-dimensional spatial profiles.

The data is analysed as supplied; **DMD does not remove the temporal mean**. A steady or background
component may consequently appear as a mode with an eigenvalue close to one and a continuous-time
eigenvalue close to zero.

Supported input extensions are `.npz` and `.mat`. The selected component must be present in the file
and contain numeric data.

## Algorithm

Let the snapshot matrix be

\[
X = [x_0, x_1, \ldots, x_{N_t-1}] \in \mathbb{R}^{N \times N_t}.
\]

The time-shifted matrices are

\[
X_1 = X[:, :-1], \qquad X_2 = X[:, 1:],
\]

so that \(X_2 \approx A X_1\), where \(A\) is the unknown linear evolution operator.

| Step | Formula in `dmd` | Implementation |
| --- | --- | --- |
| snapshot pairs | \(X_1=X[:, :-1]\), \(X_2=X[:,1:]\) | Consecutive columns of the input matrix |
| economy SVD | \(X_1=U S V^H\) | `numpy.linalg.svd(..., full_matrices=False)` |
| truncation | \(r=\min(\mathrm{rank}(X_1),\text{rank})\) | `--rank` / `rank`; numerical singular values below the implementation tolerance are discarded |
| reduced operator | \(\widetilde A=U_r^H X_2 V_r S_r^{-1}\) | Low-dimensional operator of size \(r\times r\) |
| eigendecomposition | \(\widetilde A W=W\Lambda\) | Eigenvalues \(\lambda_j\) and eigenvectors \(W\) |
| continuous-time spectrum | \(\omega_j=\log(\lambda_j)/\Delta t\) | `omega = log(lam) / dt` |
| DMD modes | \(\Phi=X_2V_rS_r^{-1}W\) | Exact DMD (default) |
| projected modes | \(\Phi=U_rW\) | `--method projected` |
| amplitudes | \(b=\Phi^\dagger x_0\) | Least-squares fit to the first snapshot |
| time dynamics | \(b_j(t)=b_j e^{\omega_jt}\) | `dynamics` |
| reconstruction | \(X_{\mathrm{DMD}}(t)=\Re[\Phi(b\odot e^{\omega t})]\) | Saved as `DMD_reconstructed.npy` |

Here, \(H\) denotes the conjugate transpose and \(\Phi^\dagger\) is the least-squares
(pseudo-inverse) solution used to determine the initial modal amplitudes.

The continuous-time eigenvalue is

\[
\omega_j = \sigma_j + i\,2\pi f_j,
\]

where

\[
\sigma_j=\Re(\omega_j) \quad [\mathrm{s}^{-1}],
\qquad
f_j=\frac{\Im(\omega_j)}{2\pi} \quad [\mathrm{Hz}].
\]

A positive growth rate indicates a growing mode, a negative growth rate indicates a decaying mode,
and a rate close to zero indicates a neutral mode. The discrete-time eigenvalue magnitude also
provides a stability interpretation: values outside the unit circle grow, values inside decay, and
values on the unit circle are neutral.

Modes are sorted by the amplitude measure

\[
A_j=|b_j|\,\|\phi_j\|_2.
\]

The arbitrary complex phase of each mode is fixed so that its largest-magnitude spatial element is
real and positive. Eigenvalues whose magnitude is below the implementation threshold are discarded.
The implementation does not perform temporal mean subtraction.

## Exact and projected DMD

- **Exact DMD** (default): computes \(\Phi=X_2V_rS_r^{-1}W\). This is the exact-DMD mode
  construction used in the implementation.
- **Projected DMD**: computes \(\Phi=U_rW\), projecting the modes onto the truncated POD subspace.

Both methods use the same reduced eigendecomposition and modal-amplitude least-squares fit. Choose
the method based on the analysis objective and report the choice when presenting results.

## Choosing the analysis parameters

- **Time step (`dt`).** Supply the time between consecutive snapshots in seconds. It must be
  positive. Frequencies and growth rates are calculated from this value.
- **Truncation rank (`rank`).** The requested rank limits the number of retained singular
  directions and hence the number of computed modes. The effective rank can be smaller because
  of the available matrix dimensions or numerically negligible singular values.
- **Component (`component`).** Select `U`, `V`, `W` or `Vmag`. The default is `U`.
- **DMD method (`method`).** Use `exact` (default) or `projected`.
- **Prediction (`predict`).** Adds the requested number of future snapshots to the modal time
  dynamics and, when saving, to the reconstructed data. Prediction is an extrapolation of the
  fitted DMD model, not an additional measurement.
- **Spatial dimensions (`dim`).** Supply `nx ny` if the input file does not contain `dim`, or to
  override the dimensions stored in the file. The product must equal `N`.
- **Flattening order (`order`).** Use `C` for NumPy row-major data (default) or `F` for MATLAB
  column-major data. The selected order must match the way the original fields were flattened.
- **Figure resolution (`dpi`).** Applies to figures written by the `save` command; default is 300.
- **Progress display.** Progress bars can be disabled with `--no-progress`.

The time vector is \(t_k=k\Delta t\), including predicted time instances when `predict` is nonzero.

## Commands and outputs

| command | purpose |
| --- | --- |
| `dmd save` | Run DMD and save arrays, CSV data, figures and a full reconstruction |
| `dmd preview` | Run DMD and display figures without writing result files |
| `dmd reconstruct` | Rebuild data from saved DMD results using all modes or a selected subset |

### 1. Save results

```bash
python dmd.py save -i piv_data.npz -c U -o ./results -t 0.002 -r 20
```

For MATLAB-flattened fields and a prediction of 100 additional snapshots:

```bash
python dmd.py save -i piv_data.mat -c W -o ./results -t 0.002 -r 20 --order F --predict 100
```

To select a spatial grid explicitly:

```bash
python -m dmd save -i piv_data.npz -c V -o ./results -t 0.002 -r 10 --dim 120 80
```

The output directory is created as:

```text
<output-dir>/<input-file-stem>_<YYYYMMDD>/<component>/
```

For example, an input named `piv_data.npz` analysed for component `U` is saved below a
date-stamped `piv_data_YYYYMMDD/U/` directory.

### 2. Preview without saving

```bash
python -m dmd preview -i piv_data.npz -c V -t 0.002 -r 10 --dim 120 80
```

The preview command displays the DMD figures and does not write result files. It can be useful for
checking the selected component, rank and spatial representation before running a saved analysis.

### 3. Reconstruct from saved results

Use all saved modes:

```bash
python -m dmd reconstruct -p ./results/piv_data_YYYYMMDD/U
```

Use only the four leading modes:

```bash
python -m dmd reconstruct -p ./results/piv_data_YYYYMMDD/U -r 4
```

Reconstruct a frequency band from 4.5 to 5.5 Hz:

```bash
python -m dmd reconstruct -p ./results/piv_data_YYYYMMDD/U --fmin 4.5 --fmax 5.5
```

Reconstruct the background (steady) contribution:

```bash
python -m dmd reconstruct -p ./results/piv_data_YYYYMMDD/U --part background
```

Reconstruct the foreground (non-background) contribution:

```bash
python -m dmd reconstruct -p ./results/piv_data_YYYYMMDD/U --part foreground
```

Predict 50 additional snapshots and write to a specified file:

```bash
python -m dmd reconstruct -p ./results/piv_data_YYYYMMDD/U \
    --predict 50 -o ./results/predicted_reconstruction.npy
```

The `reconstruct` command reads the saved modes, spectrum and analysis metadata. It does not need
the original input file.

### Reconstruction selection

The reconstruction command supports the following selection options:

| option | meaning |
| --- | --- |
| `-p`, `--dmd-dir` | Required directory containing saved DMD results |
| `-r`, `--top` | Use the leading \(K\) modes in amplitude-sorted order |
| `--fmin` | Retain modes with absolute frequency \(\geq\) this value [Hz] |
| `--fmax` | Retain modes with absolute frequency \(\leq\) this value [Hz] |
| `--part all` | Use all selected modes (default) |
| `--part background` | Retain modes with \(|\omega| < \text{omega-tol}\) |
| `--part foreground` | Retain modes with \(|\omega| \geq \text{omega-tol}\) |
| `-tol`, `--omega-tol` | Threshold for background/foreground classification [1/s], default `0.01` |
| `--predict` | Number of extra snapshots beyond the original record, default `0` |
| `-o`, `--output` | Output `.npy` filename |
| `--chunk` | Number of snapshots reconstructed per block, default `32` |
| `--no-progress` | Disable progress bars |

Frequency selection uses absolute frequency, so positive and negative members of an oscillatory pair
are treated consistently. When a selected mode has a complex-conjugate partner in the saved
eigenvalue set, that partner is included automatically. This preserves the real-valued oscillation
when reconstructing real-valued input data.

If `--output` is omitted, the reconstructed array is written into the DMD result directory with a
filename identifying the number of selected modes and, when applicable, the prediction count.

## Output files

The `save` command writes the following files into the component result directory:

| file | contents |
| --- | --- |
| `DMD_modes.npy` | Complex DMD modes, shape `[N, r]` |
| `DMD_dynamics.npy` | Complex modal dynamics, shape `[r, Nt + predict]` |
| `DMD_spectrum.npz` | Eigenvalues, continuous-time eigenvalues, growth rates, frequencies, amplitudes, initial amplitudes and periods |
| `DMD_info.npz` | Grid dimensions, flattening order, time step, component, effective rank, snapshot count, prediction count and method |
| `DMD_eigs.csv` | Mode number, amplitude, real/imaginary eigenvalue parts, eigenvalue magnitude, growth rate, frequency, period and amplitude coefficients |
| `DMD_mode_<i>.png` | Real part of each DMD mode; 2D image when grid dimensions are known, otherwise a 1D profile |
| `DMD_dynamics.png` | Real part of the time dynamics for each mode |
| `DMD_eigs.png` | Discrete eigenvalues in the complex \(\lambda\)-plane, including the unit circle |
| `DMD_omega.png` | Growth rate versus frequency in the continuous-time \(\omega\)-plane |
| `DMD_spectrum.png` | Modal amplitude versus frequency |
| `DMD_reconstructed.png` | Comparison of an original middle snapshot and its DMD approximation |
| `DMD_reconstructed.npy` | Full reconstructed data, shape `[N, Nt + predict]`, stored as float32 |

The saved mode and dynamics arrays are stored as complex64. The reconstruction is stored as float32.
The spectrum and information metadata are stored in NumPy `.npz` archives.

## Python API

The main class is `modeflow.dmd.DMD`, also exported from the `modeflow` package.

```python
from modeflow.dmd import DMD

dmd = DMD(
    source="piv_data.npz",
    dt=0.002,
    component="U",
    rank=20,
    method="exact",
    predict=0,
    progress=True,
)

dmd.fit()
```

`fit()` computes the decomposition, prints a short summary, generates the mode, dynamics and
spectrum figures, and displays the reconstruction comparison. To save results, provide
`target_dir` and set `save_results=True`:

```python
from modeflow.dmd import DMD

dmd = DMD(
    source="piv_data.npz",
    dt=0.002,
    component="U",
    rank=20,
    method="exact",
    predict=50,
    target_dir="results",
    save_results=True,
    dpi=300,
    progress=True,
)

dmd.fit()
print(model.out_dir)
```

### Constructor arguments

| argument | description |
| --- | --- |
| `source` | Path to a `.npz` or `.mat` input file |
| `dt` | Time between snapshots [s], required and positive |
| `component` | `U`, `V`, `W` or `Vmag`; default `U` |
| `rank` | Requested truncation rank; default `50` |
| `method` | `exact` or `projected`; default `exact` |
| `predict` | Number of future snapshots; default `0` |
| `dim` | Optional `(nx, ny)` grid dimensions; otherwise uses file metadata |
| `order` | `C` or `F` flattening order; default `C` |
| `target_dir` | Parent output directory; required when `save_results=True` |
| `visualize` | Whether figures are displayed interactively |
| `save_results` | Whether arrays, CSV files and figures are saved |
| `dpi` | Saved figure resolution; default `300` |
| `progress` | Whether progress bars are shown; default `True` |

### Useful model attributes

After `compute()` or `fit()` has run, the principal results are available as attributes:

| attribute | description |
| --- | --- |
| `X` | Loaded snapshot matrix, shape `[N, Nt]` |
| `dim` | Spatial dimensions, if known |
| `nt` | Number of input snapshots |
| `r` | Effective number of retained DMD modes |
| `lam` | Discrete-time eigenvalues |
| `omega` | Continuous-time eigenvalues, `log(lam) / dt` |
| `phi` | DMD modes, shape `[N, r]` |
| `b` | Initial modal amplitudes |
| `amp` | Amplitude measure `abs(b) * norm(phi, axis=0)` |
| `growth` | Growth/decay rates, `real(omega)` `[1/s]` |
| `freq` | Frequencies, `imag(omega) / (2*pi)` `[Hz]` |
| `t` | Time vector, including predicted times if requested |
| `dynamics` | Complex modal dynamics, shape `[r, Nt + predict]` |
| `out_dir` | Output directory when saving is enabled |

The class also provides `load_data()`, `compute()`, `plot_modes()`, `plot_dynamics()`,
`plot_spectra()` and `fit()` methods.

### Reconstructing through the Python API

The static method `DMD.reconstruct_from_files()` rebuilds the data from a saved DMD result folder:

```python
from modeflow.dmd import DMD

output_path = DMD.reconstruct_from_files(
    "results/piv_data_YYYYMMDD/U",
    top=4,
    predict=50,
    chunk=32,
    progress=True,
)

print(output_path)
```

Optional arguments include `top`, `fmin`, `fmax`, `part`, `omega_tol`, `predict`, `chunk`,
`output` and `progress`. The method returns the path to the generated `.npy` reconstruction.
The selected modes' complex-conjugate partners are included automatically when present.

## Practical checks and limitations

- Confirm that the input matrix is arranged as `[N, Nt]`, not `[Nt, N]`.
- Confirm that `dt` is expressed in seconds and matches the acquisition interval.
- Confirm that `dim[0] * dim[1]` equals the number of spatial rows `N`.
- Use `--order F` for MATLAB column-major flattened fields; do not select it solely because the
  source file has a `.mat` extension—the flattening order of the stored data must be known.
- Select a truncation rank appropriate to the data and inspect the resulting modes and spectra.
- DMD does not subtract the temporal mean. Interpret near-zero-frequency/background modes in that
  context.
- Future snapshots are model extrapolations. Their reliability depends on how well the fitted
  DMD modes represent the underlying dynamics.
- Reconstruction requires the saved `DMD_modes.npy`, `DMD_spectrum.npz` and `DMD_info.npz` files.

The implementation checks for invalid component names, non-positive time steps, invalid ranks,
unsupported methods and flattening orders, negative prediction counts, invalid figure resolution,
missing input files, unsupported file extensions, non-numeric or incorrectly shaped data,
inconsistent grid dimensions and zero-valued data.

## References

- P. J. Schmid, “Dynamic mode decomposition of numerical and experimental data,” *Journal of Fluid
  Mechanics*, 656, 5–28 (2010). https://doi.org/10.1017/S0022112010001217
- J. H. Tu, C. W. Rowley, D. M. Luchtenburg, S. L. Brunton and J. N. Kutz, “On dynamic mode
  decomposition: Theory and applications,” *Journal of Computational Dynamics*, 1(2), 391–421
  (2014). https://doi.org/10.3934/jcd.2014.1.391
