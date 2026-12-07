# snap-pod: Snapshot Proper Orthogonal Decomposition

Implements **Snapshot Proper Orthogonal Decomposition (POD)** using the
method of snapshots described by Sirovich (1987). Instead of applying a
direct singular value decomposition to the full spatial-by-time data
matrix, the implementation forms and diagonalizes the smaller temporal
correlation matrix. This approach is useful when the number of spatial
grid points is much larger than the number of time snapshots.

The command-line interface is `snap-pod`, and the principal Python class
is `modeflow.snap_pod.SnapshotPOD`.

## Input data

Snapshot POD reads a `.npz` or `.mat` file containing one or more
velocity components:

-   `U`, `V`, `W` and/or `Vmag`: numeric matrices with shape
    `[nx * ny, Nt]`.
-   `dim`: spatial grid dimensions `[nx, ny]`.

Each component must already be flattened, with one snapshot per column.
The product `nx * ny` must equal the number of rows. The `dim` metadata
is required unless dimensions are supplied explicitly with `--dim`.

The expected data layout is:

``` text
X.shape = (nx * ny, Nt)
          |       |
          |       +-- time snapshots (columns)
          +---------- flattened spatial grid points (rows)
```

The fields may have been flattened in NumPy C order (row-major) or
MATLAB F order (column-major). Select the corresponding `--order` when
the modes are reshaped for plotting. The flattening order does not
change the POD algebra; it determines the spatial arrangement of the
displayed modes.

The selected component must exist in the input file and contain numeric
data. At least two snapshots are required.

## Algorithm

Let the data matrix be

\[
X=\[x_0,x_1,`\ldots`{=tex},x\_{N_t-1}\]`\in`{=tex}`\mathbb{R}`{=tex}\^{N`\times `{=tex}N_t},
\]

where (N=nx,ny). The implementation transposes the data internally so
that each row represents one time snapshot.

### 1. Temporal mean removal

The temporal mean is calculated at each spatial point and subtracted:

\[
`\overline `{=tex}x=`\frac{1}{N_t}`{=tex}`\sum`{=tex}\_{k=0}\^{N_t-1}x_k,
`\qquad`{=tex} X'=X-`\overline `{=tex}x. \]

The mean is stored separately as `POD_mean.npy`. If NaNs are present, a
NaN-aware temporal mean is calculated. NaN values in the mean-subtracted
fluctuations are then set to zero so that the correlation matrix and
eigenproblem remain finite.

### 2. Temporal correlation matrix

The method of snapshots forms the temporal correlation matrix:

\[ C=X'\^T X'`\in`{=tex}`\mathbb{R}`{=tex}\^{N_t`\times `{=tex}N_t}. \]

The implementation accumulates this matrix in float64 using blocks of
spatial grid points. This avoids constructing an additional full-size
correlation product in one operation and reduces memory pressure when
the spatial dimension is large.

### 3. Eigenvalue decomposition

The symmetric correlation matrix is diagonalized:

\[ C V=V`\Lambda`{=tex}, \]

where the eigenvalues are sorted in descending order and clipped to
non-negative values. The singular values are

\[ s_i=`\sqrt{\lambda_i}`{=tex}. \]

Numerically negligible singular values are discarded using the
implementation threshold

\[ s_i \> 10\^{-3}s_1. \]

If all snapshots are identical, no nonzero fluctuation modes remain and
the calculation stops with an error.

### 4. Spatial modes and temporal coefficients

The spatial modes are reconstructed from the temporal eigenvectors:

\[ `\phi`{=tex}\_i=`\frac{X'v_i}{s_i}`{=tex}. \]

The implementation stores the spatial modes as rows internally during
calculation and writes them as columns in `POD_modes.npy`. The modes are
orthonormal in the unweighted Euclidean inner product, subject to
numerical precision.

The temporal coefficients are

\[ a_i(t_k)=s_i v_i(k). \]

The reconstruction using the first (r) modes is

\[ X_r=`\overline `{=tex}x+`\Phi`{=tex}\_r A_r, \]

where (`\Phi`{=tex}\_r) contains the selected spatial modes and (A_r)
contains their temporal coefficients.

### 5. Energy and optimal rank

The cumulative energy ratio is calculated from the POD eigenvalues:

\[ E(r)= `\frac{\sum_{i=1}^{r}\lambda_i}`{=tex}
{`\sum`{=tex}\_{i=1}\^{K}`\lambda`{=tex}\_i}. \]

The optimal rank is the smallest (r) satisfying the selected energy
target:

\[ r\_{`\mathrm{opt}`{=tex}}=
`\min`{=tex}{r:E(r)`\geq `{=tex}E\_{`\mathrm{target}`{=tex}}}. \]

The default target is 0.99 (99% of the retained fluctuation energy). The
number of modes plotted is controlled separately by `num_modes`.

When saving results, the implementation stores at least the optimal-rank
number of modes and coefficients, even if fewer modes were requested for
plotting. This allows the saved files to support a reconstruction at the
selected energy rank.

  ------------------------------------------------------------------------------------------------------------------------------------
  step                    formula                                                                             implementation
  ----------------------- ----------------------------------------------------------------------------------- ------------------------
  mean removal            (X'=X-`\overline `{=tex}x)                                                          NaN-aware mean; saved as
                                                                                                              `POD_mean.npy`

  correlation matrix      (C=X'\^T X')                                                                        Accumulated in float64
                                                                                                              over spatial blocks

  eigenproblem            (CV=V`\Lambda`{=tex})                                                               `numpy.linalg.eigh`

  singular values         (s_i=`\sqrt{\lambda_i}`{=tex})                                                      Descending order;
                                                                                                              numerical rank threshold
                                                                                                              (10\^{-3}s_1)

  spatial modes           (`\phi`{=tex}\_i=X'v_i/s_i)                                                         Orthonormal spatial
                                                                                                              modes

  coefficients            (a_i(t)=s_i v_i(t))                                                                 Saved as
                                                                                                              `POD_coefficients.npy`

  energy ratio            (E(r)=`\sum`{=tex}\_{i=1}\^r`\lambda`{=tex}\_i/`\sum`{=tex}\_i`\lambda`{=tex}\_i)   `--energy`, default
                                                                                                              `0.99`

  coefficient spectrum    Welch PSD of leading coefficients                                                   Hann window, spectrum
                                                                                                              scaling
  ------------------------------------------------------------------------------------------------------------------------------------

## Choosing the analysis parameters

-   **Time step (`dt`).** Supply the interval between snapshots in
    seconds. It is used to construct the frequency axis for the
    coefficient power spectral densities.
-   **Component (`component`).** Select `U`, `V`, `W` or `Vmag`. The
    default is `U`.
-   **Number of modes (`num_modes`).** Controls how many leading modes
    are plotted and how many coefficient traces and PSD curves are
    displayed. The default is 4.
-   **Energy target (`energy`).** Defines the cumulative
    fluctuation-energy fraction used to determine the optimal rank. The
    default is 0.99 and must be strictly between 0 and 1.
-   **Grid dimensions (`dim`).** The product `nx * ny` must equal the
    number of rows in the input component. Dimensions are read from the
    file unless supplied with `--dim`; an explicit value overrides the
    file metadata.
-   **Flattening order (`order`).** Use `C` for NumPy row-major
    flattening or `F` for MATLAB column-major flattening. This setting
    affects the spatial layout of mode plots, not the decomposition.
-   **Colour bar limits (`clim`).** Optional `(vmin, vmax)` values for mode
    images. If omitted, each mode is displayed with symmetric limits
    about zero based on its maximum absolute value.
-   **Figure resolution (`dpi`).** Controls the resolution of saved
    figures; default is 300.
-   **Progress display.** Progress bars can be disabled with
    `--no-progress`.

The power spectral density (PSD) of each plotted temporal coefficient is calculated using Welch's
method with a Hann window, `scaling="spectrum"` and `nperseg=min(256, Nt)`. 
The sampling frequency is (f_s=1/dt), and the
Nyquist frequency is (1/(2dt)).

## Commands

  -----------------------------------------------------------------------
  command                             purpose
  ----------------------------------- -----------------------------------
  `snap-pod save`                     Run Snapshot POD and save arrays,
                                      CSV files and figures

  `snap-pod preview`                  Run the analysis and display
                                      figures without writing result
                                      files

  `snap-pod replot`                   Plot modes from a previously saved
                                      `POD_modes.npy`

  `snap-pod reconstruct`              Rebuild the data from saved modes,
                                      coefficients and mean
  -----------------------------------------------------------------------

### 1. Save a Snapshot POD analysis

``` bash
python -m snap-pod save -i piv_data.npz -c U -o ./results -t 0.002 -m 6
```

Specify the energy target and grid dimensions:

``` bash
python -m snap-pod save -i piv_data.npz -c W -o ./results -t 0.002 -e 0.995 --dim 120 80
```

For data flattened in MATLAB column-major order:

``` bash
python -m snap-pod save -i piv_data.mat -c V -o ./results -t 0.001 --order F -m 8
```

To display the figures while saving:

``` bash
python -m snap-pod save -i piv_data.npz -c U -o ./results -t 0.002 -m 6 --show
```

The result directory is:

``` text
<output-dir>/<input-file-stem>_<YYYYMMDD>/<component>/
```

For example, an input file `piv_data.npz` and component `U` produce a
directory below:

``` text
results/piv_data_YYYYMMDD/U/
```

### 2. Preview without saving

``` bash
python -m snap-pod preview -i piv_data.npz -c V -t 0.002 -e 0.99
```

The preview command computes the decomposition and displays the mode,
coefficient, energy, PSD and reconstruction-check figures without
writing result files.

### 3. Replot saved modes

Plot the first four modes from a saved mode array:

``` bash
python -m snap-pod replot -p ./results/piv_data_YYYYMMDD/U/POD_modes.npy -m 4
```

Save the mode figures in a separate directory:

``` bash
python -m snap-pod replot -p ./results/piv_data_YYYYMMDD/U/POD_modes.npy -m 6 -o ./selected_modes
```

If the grid dimensions are not available in the adjacent `POD_info.npz`, provide them explicitly:

``` bash
python -m snap-pod replot -p ./POD_modes.npy --dim 120 80 --order F -o ./selected_modes
```

The replot command reads the stored mode array. The grid dimensions are
read from the adjacent metadata file when available, or can be supplied
using `--dim`. The selected flattening order must match the original
data layout.

### 4. Reconstruct the original data

Use all saved modes and add the temporal mean:

``` bash
python -m snap-pod reconstruct -p ./results/piv_data_YYYYMMDD/U/POD_modes.npy
```

Use only the first ten modes:

``` bash
python -m snap-pod reconstruct -p ./results/piv_data_YYYYMMDD/U/POD_modes.npy -r 10
```

Specify a different output file:

``` bash
python -m snap-pod reconstruct -p ./results/piv_data_YYYYMMDD/U/POD_modes.npy \
    -r 10 -o ./results/reconstruction_rank10.npy
```

Reconstruct the fluctuation field without adding the mean:

``` bash
python -m snap-pod reconstruct -p ./results/piv_data_YYYYMMDD/U/POD_modes.npy --no-mean
```

The reconstruction is performed in blocks of snapshots and written to a
memory-mapped `.npy` file. Its array layout is `[nx * ny, Nt]`, matching
the input component layout.

## Command-line options

The `save` and `preview` commands share the following analysis options:

  -----------------------------------------------------------------------
  option                              description
  ----------------------------------- -----------------------------------
  `-i`, `--input`, `--input-dir`      Required `.npz` or `.mat` input
                                      file

  `-c`, `--component`                 `U`, `V`, `W` or `Vmag`; default
                                      `U`

  `-t`, `--dt`                        Required time step between
                                      snapshots \[s\]

  `-m`, `--num-modes`                 Number of modes to plot; default
                                      `4`

  `-e`, `--energy`                    Energy target for optimal rank;
                                      default `0.99`

  `-d`, `--dim NX NY`                 Grid dimensions; required if the
                                      file has no `dim`

  `-ord`, `--order`                   `C` or `F` flattening order;
                                      default `C`

  `-cb`, `--cbar-limit VMIN VMAX`     Optional colour-bar limits

  `--no-progress`                     Disable progress bars
  -----------------------------------------------------------------------

Additional `save` options:

  option                 description
  ---------------------- ----------------------------------------
  `-o`, `--output-dir`   Required output root directory
  `--dpi`                Saved figure resolution; default `300`
  `--show`               Also display figures while saving

Additional `replot` options:

  -----------------------------------------------------------------------
  option                              description
  ----------------------------------- -----------------------------------
  `-p`, `--path`                      Required path to `POD_modes.npy`

  `-m`, `--num-modes`                 Number of modes to plot; defaults
                                      to all saved modes

  `-d`, `--dim NX NY`                 Optional grid dimensions

  `-ord`, `--order`                   Flattening order for plotting;
                                      default `C`

  `-cb`, `--cbar-limit VMIN VMAX`     Optional colour-bar limits

  `-o`, `--output-dir`                Output directory for figures;
                                      otherwise figures are displayed

  `--dpi`                             Figure resolution; default `300`

  `--show`                            Display figures even when saving
  -----------------------------------------------------------------------

Additional `reconstruct` options:

  -----------------------------------------------------------------------
  option                              description
  ----------------------------------- -----------------------------------
  `-p`, `--modes-path`                Required path to `POD_modes.npy`

  `-c`, `--coeffs-path`               Path to `POD_coefficients.npy`;
                                      defaults to the same directory

  `-mu`, `--mean-path`                Path to `POD_mean.npy`; defaults to
                                      the same directory

  `--no-mean`                         Do not add the mean back

  `-r`, `--rank`                      Number of leading modes to use;
                                      defaults to all saved modes

  `-o`, `--output`                    Output `.npy` file; defaults to
                                      `reconstructed_rank<k>.npy` beside
                                      the modes

  `-ch`, `--chunk`                    Number of snapshots reconstructed
                                      per block; default `32`

  `--no-progress`                     Disable progress bars
  -----------------------------------------------------------------------

## Output files

The `save` command writes the following files into the component result
directory:

  -----------------------------------------------------------------------
  file                                contents
  ----------------------------------- -----------------------------------
  `POD_modes.npy`                     Spatial POD modes, shape `[N, K]`,
                                      with modes in columns

  `POD_coefficients.npy`              Temporal coefficients, shape
                                      `[K, Nt]`

  `POD_mean.npy`                      Removed temporal mean, shape `[N]`

  `POD_info.npz`                      Grid dimensions, flattening order,
                                      time step, component, optimal rank
                                      and number of snapshots

  `mode_energies.csv`                 Mode index, normalized
                                      singular-value percentage and
                                      cumulative energy ratio

  `mode_<i>.png`                      Spatial image of mode `i`

  `POD_coefficients.png`              Temporal coefficient histories for
                                      the plotted modes

  `energy_ratio.png`                  Cumulative energy ratio and
                                      indicated optimal rank

  `POD_energies.png`                  Normalized singular values plotted
                                      against mode number

  `PSD.png`                           Welch PSD of the plotted temporal
                                      coefficients

  `psd_result_mode_<i>.csv`           PSD and frequency values for
                                      coefficient `i`

  `reconstructed_snapshot.png`        Visual comparison of the first raw
                                      snapshot and its optimal-rank
                                      reconstruction
  -----------------------------------------------------------------------

`POD_modes.npy` and `POD_coefficients.npy` contain at least the
optimal-rank number of modes when saving is enabled. If more modes were
requested for plotting than the optimal rank, the larger requested
number is saved. If fewer modes were requested, the optimal-rank number
is still saved to support reconstruction at the energy target.

The CSV column `s_norm (%)` is the normalized singular value
(100s_i/`\sum`{=tex}\_j s_j). The cumulative `energy_ratio` is
calculated from the eigenvalues (s_i\^2), not from the normalized
singular values.

## Python API

The main class is `modeflow.snap_pod.SnapshotPOD`, exported from the
package.

``` python
from modeflow.snap_pod import SnapshotPOD

snpod = SnapshotPOD(
    source="piv_data.npz",
    dt=0.002,
    component="U",
    num_modes=4,
    energy=0.99,
    order="C",
)

snpod.fit()
```

To save the arrays, CSV files and figures:

``` python
from modeflow.snap_pod import SnapshotPOD

snpod = SnapshotPOD(
    source="piv_data.npz",
    dt=0.002,
    component="U",
    num_modes=6,
    energy=0.99,
    dim=(120, 80),
    order="C",
    target_dir="results",
    save_results=True,
    dpi=300,
    progress=True,
)

snpod.fit()
print(model.out_dir)
print("Optimal rank:", model.r)
```

### Constructor arguments

  -----------------------------------------------------------------------
  argument                            description
  ----------------------------------- -----------------------------------
  `source`                            Path to `.npz` or `.mat` input file

  `dt`                                Time between snapshots \[s\],
                                      required and positive

  `component`                         `U`, `V`, `W` or `Vmag`; default
                                      `U`

  `num_modes`                         Number of leading modes to plot;
                                      default `4`

  `energy`                            Cumulative energy target for
                                      optimal rank; default `0.99`

  `dim`                               Optional `(nx, ny)` dimensions;
                                      overrides file metadata

  `order`                             `C` or `F` flattening order;
                                      default `C`

  `clim`                              Optional `(vmin, vmax)` colour
                                      limits for mode plots

  `target_dir`                        Parent output directory; required
                                      when `save_results=True`

  `visualize`                         Display figures interactively

  `save_results`                      Save arrays, CSV files and figures

  `dpi`                               Saved figure resolution; default
                                      `300`

  `progress`                          Show progress bars; default `True`
  -----------------------------------------------------------------------

### Useful model attributes

After `compute()` or `fit()` has run, the following attributes are
available:

  -----------------------------------------------------------------------
  attribute                           description
  ----------------------------------- -----------------------------------
  `dim`                               Spatial dimensions `(nx, ny)`

  `nt`                                Number of input snapshots

  `mean`                              Removed temporal mean, shape `[N]`

  `s`                                 Retained singular values

  `Vt`                                Transposed temporal eigenvectors
                                      for the retained numerical rank

  `energy_ratio`                      Cumulative energy ratio

  `r`                                 Optimal rank for the requested
                                      energy target

  `m`                                 Number of modes selected for
                                      plotting

  `modes`                             Spatial modes, stored internally as
                                      `[K, N]`

  `coeffs`                            Temporal coefficients, shape
                                      `[K, Nt]`

  `out_dir`                           Output directory when saving is
                                      enabled
  -----------------------------------------------------------------------

The class provides `load_data()`, `compute()`, `plot_energy()`,
`plot_modes()`, `plot_coefficients()`, `plot_psd()`,
`reconstructed_data()` and `fit()`.

### Replot modes through the Python API

``` python
from modeflow.snap_pod import SnapshotPOD

SnapshotPOD.plot_all_modes(
    "results/piv_data_YYYYMMDD/U/POD_modes.npy",
    output_dir="selected_modes",
    num_modes=6,
    dpi=300,
    progress=True,
)
```

The method reads `POD_info.npz` beside the mode array when available to
obtain grid dimensions and, unless supplied explicitly, flattening
order. The `dim` argument can be supplied if the metadata file is
unavailable. The method writes figures when `output_dir` is provided;
otherwise it displays them when visualization is enabled.

### Reconstruct through the Python API

``` python
from modeflow.snap_pod import SnapshotPOD

output_path = SnapshotPOD.reconstruct_from_files(
    "results/piv_data_YYYYMMDD/U/POD_modes.npy",
    rank=10,
    chunk=32,
    progress=True,
)

print(output_path)
```

Optional arguments are `coeff_path`, `output`, `mean_path`, `use_mean`,
`rank`, `chunk` and `progress`. The method returns the output path. It
reconstructs

\[ X\_{`\mathrm{rec}`{=tex}}=`\overline `{=tex}x+`\Phi`{=tex}\_r A_r \]

when `use_mean=True`, or the fluctuation field (`\Phi`{=tex}\_r A_r)
when `use_mean=False`. The result is written block by block to avoid
requiring the full reconstructed matrix in memory.

## Practical checks and limitations

-   Confirm that the input component is arranged as `[nx * ny, Nt]`, not
    `[Nt, nx * ny]`.
-   The `dim` metadata or explicit `--dim` is required. Its product must
    equal the number of spatial rows.
-   Select the correct flattening order for mode visualization. The
    choice does not affect the computed singular values or energy
    ratios.
-   The time step must be positive and expressed in seconds if the PSD
    frequency axis is to be interpreted in hertz.
-   The energy target must be strictly between zero and one.
-   The number of plotted modes is separate from the optimal energy
    rank.
-   The numerical rank is limited by the singular-value threshold
    (10\^{-3}s_1).
-   NaNs are handled using a NaN-aware mean; after mean removal, missing
    fluctuation values are set to zero. This permits computation but
    does not replace a physically justified missing-data treatment.
-   The saved reconstruction uses the modes and coefficients that were
    saved by the `save` command. When saving, at least the optimal-rank
    number of modes is retained.
-   Reconstruction requires compatible `POD_modes.npy` and
    `POD_coefficients.npy` arrays. The mean is added by default when
    `POD_mean.npy` is available.
-   The coefficient PSD uses a Hann window, spectrum scaling and a
    segment length of `min(256, Nt)`.

The implementation validates the input file, component, dimensions,
numeric data, time step, energy target, mode count, flattening order,
colour limits and figure resolution. It requires at least two snapshots
and reports an error if all snapshots are identical after mean removal.

## Reference

-   L. Sirovich, "Turbulence and the dynamics of coherent structures.
    Part I: Coherent structures," *Quarterly of Applied Mathematics*,
    45(3), 561--571 (1987).
