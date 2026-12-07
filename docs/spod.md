# spod: Spectral Proper Orthogonal Decomposition with Welch's method

Implements **Spectral Proper Orthogonal Decomposition (SPOD)** using
Welch's method, following Schmidt & Colonius (2020). SPOD identifies
frequency-dependent, energy-ranked coherent structures in time-resolved
experimental data. The implementation computes the spectral modes and
eigenvalue spectrum independently at each non-negative Fourier
frequency.

The command-line interface is `spod`, and the principal Python class is
`modeflow.spod.SpectralPOD` (also exported as `SPOD`).

## Input data

SPOD reads a `.npz` or `.mat` file containing one or more velocity
components:

-   `U`, `V`, `W` and/or `Vmag`: numeric matrices with shape `[N, Nt]`.
-   `dim` (optional): spatial grid dimensions `[nx, ny]`, where
    `N = nx * ny`.

Here, `N` is the number of flattened spatial grid points and `Nt` is the
number of equally spaced time snapshots. Each column `Q[:, k]`
represents one snapshot. The time between consecutive snapshots is `dt`
seconds.

The expected matrix layout is:

``` text
Q.shape = (N, Nt)
          |   |
          |   +-- time snapshots (columns)
          +------ flattened spatial grid points (rows)
```

Fields are assumed to have been flattened in NumPy C order (row-major)
by default. Use `--order F` when the fields were flattened in MATLAB
column-major order. The optional `dim` and flattening order are used to
reshape modes into two-dimensional images; they do not change the SPOD
calculation itself.

If `dim` is unavailable, SPOD can still calculate the decomposition, but
spatial modes are plotted as one-dimensional profiles. If `dim` is
supplied, its product must equal `N`.

The selected component must exist in the input file and contain numeric
two-dimensional data. At least two Welch blocks are required after the
segmentation parameters have been resolved.

## Algorithm

SPOD uses the cross-spectral density (CSD) of the fluctuating data. Let

\[ Q = \[q_0,q_1,`\ldots`{=tex},q\_{N_t-1}\]
`\in `{=tex}`\mathbb{R}`{=tex}\^{N`\times `{=tex}N_t}. \]

The temporal mean is removed at each spatial point:

\[ q'*k = q_k-`\overline `{=tex}q,`\qquad`{=tex}
`\overline `{=tex}q=`\frac{1}{N_t}`{=tex}`\sum`{=tex}*{k=0}\^{N_t-1}q_k.
\]

The fluctuation snapshots are divided into overlapping Welch blocks. For
block length (N\_{`\mathrm{FFT}`{=tex}}) and overlap
(N\_{`\mathrm{ovlp}`{=tex}}), the block step is

\[
N\_{`\mathrm{step}`{=tex}}=N\_{`\mathrm{FFT}`{=tex}}-N\_{`\mathrm{ovlp}`{=tex}},
\]

and the number of complete blocks is

\[ N\_{`\mathrm{blk}`{=tex}}= `\left`{=tex}`\lfloor`{=tex}
`\frac{N_t-N_{\mathrm{ovlp}}}`{=tex}
{N\_{`\mathrm{FFT}`{=tex}}-N\_{`\mathrm{ovlp}`{=tex}}}
`\right`{=tex}`\rfloor`{=tex}. \]

For a block (k), a selected window (w_j) is applied before the discrete
Fourier transform:

\[ `\widehat `{=tex}q\^{(k)}(f_m)= `\frac{a_w}{N_{\mathrm{FFT}}}`{=tex}
`\sum`{=tex}*{j=0}\^{N*{`\mathrm{FFT}`{=tex}}-1} w_j
q'*{kN*{`\mathrm{step}`{=tex}}+j}
e\^{-i2`\pi `{=tex}jm/N\_{`\mathrm{FFT}`{=tex}}}. \]

The frequency bins are

\[ f_m=`\frac{m}{N_{\mathrm{FFT}}\,dt}`{=tex}, `\qquad`{=tex}
m=0,`\ldots`{=tex},`\left`{=tex}`\lfloor`{=tex}`\frac{N_{\mathrm{FFT}}}{2}`{=tex}`\right`{=tex}`\rfloor`{=tex}.
\]

For real-valued input, the implementation uses the real FFT and retains
the non-negative frequencies.

At each frequency, the Fourier realizations form a matrix

\[ `\widehat `{=tex}Q(f)=
\[`\widehat `{=tex}q^{(1)}(f),`\ldots`{=tex},`\widehat `{=tex}q^{(N\_{`\mathrm{blk}`{=tex}})}(f)\]
`\in`{=tex}`\mathbb{C}`{=tex}\^{N`\times `{=tex}N\_{`\mathrm{blk}`{=tex}}}.
\]

The weighted sample CSD is

\[ `\widehat `{=tex}C(f)= `\frac{\widehat Q(f)\widehat Q(f)^H_W}`{=tex}
{N\_{`\mathrm{blk}`{=tex}}-`\mathrm{ddof}`{=tex}}, \]

where the implementation applies the diagonal spatial weights (W) in the
inner product. It solves the smaller method-of-snapshots eigenproblem:

\[ `\frac{1}{N_{\mathrm{blk}}-\mathrm{ddof}}`{=tex}
`\widehat `{=tex}Q(f)\^H W`\widehat `{=tex}Q(f),`\Psi`{=tex}(f) =
`\Psi`{=tex}(f)`\Lambda`{=tex}(f). \]

The spatial modes are obtained from the Fourier realizations and
eigenvectors, then normalized so that

\[ `\Phi`{=tex}(f)\^H W`\Phi`{=tex}(f)=I. \]

The modes are defined up to a complex phase. The implementation fixes
this phase so that the largest-magnitude element of each mode is real
and positive.

  -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
  step                    operation                                                                                                                                           implementation -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
  mean removal            (q'=q-`\overline `{=tex}q)                                                                                                                          Temporal mean removed; saved as `SPOD_mean.npy`

  Welch segmentation      (N\_{`\mathrm{blk}`{=tex}}=`\lfloor`{=tex}(N_t-N\_{`\mathrm{ovlp}`{=tex}})/(N\_{`\mathrm{FFT}`{=tex}}-N\_{`\mathrm{ovlp}`{=tex}})`\rfloor`{=tex})   `--nfft`, `--novlp`

  window                  Hamming, Hann or rectangular                                                                                                                        `--window`

  window correction       (a_w=N\_{`\mathrm{FFT}`{=tex}}/`\sum `{=tex}w), or energy correction                                                                                `--window-correction`

  Fourier transform       windowed real FFT of every block                                                                                                                    `scipy.fft.rfft`

  CSD normalization       (1/(N\_{`\mathrm{blk}`{=tex}}-`\mathrm{ddof}`{=tex}))                                                                                               `--ddof`

  eigenproblem            method of snapshots at every frequency                                                                                                              (N\_{`\mathrm{blk}`{=tex}}`\times `{=tex}N\_{`\mathrm{blk}`{=tex}})
                                                                                                                                                                              eigenproblem

  mode normalization      (`\Phi`{=tex}\^H W`\Phi`{=tex}=I)                                                                                                                   weighted orthonormal modes

  confidence bounds       chi-squared interval with (2N\_{`\mathrm{blk}`{=tex}}) degrees of freedom                                                                           `--confidence`
  -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------

For real-valued data, the energy at interior positive-frequency bins is
doubled to account for the folded negative-frequency contribution. The
zero-frequency bin is not doubled, and the Nyquist bin is not doubled
when `N_FFT` is even.

## Frequency resolution and Welch parameters

The sampling frequency, Nyquist frequency, block duration and frequency
spacing are

\[ f_s=`\frac{1}{dt}`{=tex},`\qquad`{=tex}
f\_{`\max`{=tex}}=`\frac{1}{2dt}`{=tex}, \]

\[
T\_{`\mathrm{block}`{=tex}}=N\_{`\mathrm{FFT}`{=tex}}dt,`\qquad`{=tex}
`\Delta `{=tex}f=`\frac{1}{N_{\mathrm{FFT}}dt}`{=tex}. \]

-   **Block length (`nfft`).** A larger block gives finer frequency
    spacing but generally fewer Welch realizations. The default is the
    largest power of two not exceeding approximately (N_t/16), with a
    minimum starting value of 8 subject to the available record length
    and validity checks.
-   **Overlap (`novlp`).** The default is 50% overlap, `N_FFT/2`. The
    overlap must be smaller than the block length. At least two complete
    blocks are required.
-   **Window (`window`).** `hamming` is the default; `hann` and `rect`
    are also supported. Windowing reduces spectral leakage.
-   **Window correction.** `amplitude` uses
    (a_w=N\_{`\mathrm{FFT}`{=tex}}/`\sum`{=tex}\_jw_j), following the
    cited SPOD formulation. `energy` uses
    (a_w=`\sqrt{N_{\mathrm{FFT}}/\sum_jw_j^2}`{=tex}), an
    energy-preserving alternative.
-   **CSD normalization (`ddof`).** `1` (default) uses
    (1/(N\_{`\mathrm{blk}`{=tex}}-1)), as in the cited formulation. `0`
    uses (1/N\_{`\mathrm{blk}`{=tex}}), corresponding to the usual Welch
    PSD normalization. The difference is particularly relevant when the
    number of blocks is small.
-   **Number of modes (`num_modes`).** This sets the number of modes
    retained, saved and plotted at each frequency. It cannot exceed the
    number of Welch blocks.
-   **Confidence level (`confidence`).** Sets the confidence interval
    for the eigenvalues; the default is 0.99.
-   **Spatial weighting.** By default, every grid point has weight
    `dx * dy`. A `.npy` file supplied with `--weights` can provide
    nonuniform cell areas.
-   **Memory limit.** If the estimated Fourier-realization array exceeds
    `memory_limit` GB, the implementation temporarily stores it on disk
    and processes one frequency at a time.

The implementation prints the resolved block length, overlap, number of
blocks, sampling frequency, Nyquist frequency, block duration and
frequency spacing.

## Spatial weighting

The weighted inner product uses a diagonal weight matrix (W). With
constant grid spacing, each point receives the cell-area weight

\[ w_i=dx,dy. \]

Use `--dx` and `--dy` to specify the grid spacing. The defaults are both
1, giving the unweighted variance norm (W=I) up to a constant unit cell
area.

For nonuniform grids, supply a `.npy` weights array using `--weights`.
It may be one-dimensional with `N` values, or two-dimensional with shape
`(nx, ny)`. A two-dimensional array is flattened using the selected
`--order`. All weights must be finite and strictly positive. A supplied
weights file overrides `dx` and `dy`.

## Commands

  -----------------------------------------------------------------------
  command                             purpose
  ----------------------------------- -----------------------------------
  `spod save`                         Run SPOD and save arrays, CSV files
                                      and figures

  `spod preview`                      Run SPOD and display figures
                                      without writing result files

  `spod replot`                       Draw modes from saved results at
                                      selected frequencies
  -----------------------------------------------------------------------

### 1. Save an SPOD analysis

``` bash
python -m spod save -i piv_data.npz -c U -o ./results -t 0.002 --nfft 256
```

Use a MATLAB-flattened field and specify physical grid spacing:

``` bash
python -m spod save -i piv_data.mat -c V -o ./results -t 0.001 --order F --dx 0.002 --dy 0.002
```

Specify overlap, window and number of modes:

``` bash
python -m spod save -i piv_data.npz -c U -o ./results  -t 0.001 --nfft 256 --novlp 128 --window hann -m 4
```

Use a nonuniform spatial-weight file:

``` bash
python -m spod save -i piv_data.npz -c U -o ./results -t 0.001 --nfft 256 --weights cell_areas.npy
```

Select frequencies for mode plots:

``` bash
python -m spod save -i piv_data.npz -c U -o ./results -t 0.001 --nfft 256 --plot-freqs 12.5 25.0 37.5
```

By default, the strongest peaks of the leading-mode spectrum are
selected for mode plots. The peak detector searches for prominent peaks
in the logarithm of the leading-mode spectrum; if no prominent peak is
found, the strongest nonzero-frequency bin is used.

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
python -m spod preview -i piv_data.npz -c U -t 0.001 --nfft 256 --novlp 128
```

The preview command calculates SPOD and displays the spectrum and
selected modes without writing result files.

### 3. Replot saved modes

Draw modes at frequencies nearest to 12.5 and 25 Hz:

``` bash
python -m spod replot -p ./results/piv_data_YYYYMMDD/U --freqs 12.5 25.0 -m 3
```

Save the selected mode figures and complex mode arrays:

``` bash
python -m spod replot -p ./results/piv_data_YYYYMMDD/U --freqs 12.5 25.0 -m 3 -o ./selected_modes
```

If `--freqs` is omitted, the strongest peaks of the saved leading-mode
spectrum are used. Each requested frequency is mapped to the nearest
frequency bin in the saved spectrum. If `--output-dir` is omitted, the
figures are displayed rather than saved.

## Command-line options

The `save` and `preview` commands share the following analysis options:

  -----------------------------------------------------------------------
  option                              description
  ----------------------------------- -----------------------------------
  `-i`, `--input`                     Required `.npz` or `.mat` input
                                      file

  `-c`, `--component`                 `U`, `V`, `W` or `Vmag`; default
                                      `U`

  `-t`, `--dt`                        Required time step between
                                      snapshots \[s\]

  `--dim NX NY`                       Optional spatial dimensions;
                                      otherwise read from the file

  `--order {C,F}`                     Flattening order; default `C`

  `--nfft`                            Number of snapshots per Welch block

  `--novlp`                           Number of overlapping snapshots;
                                      default `nfft/2`

  `-win`, `--window`                  `hamming`, `hann` or `rect`;
                                      default `hamming`

  `--window-correction`               `amplitude` or `energy`; default
                                      `amplitude`

  `--ddof`                            CSD normalization choice, `0` or
                                      `1`; default `1`

  `--confidence`                      Eigenvalue confidence level;
                                      default `0.99`

  `--dx`, `--dy`                      Grid spacing; defaults `1.0`

  `--weights`                         Optional `.npy` file of positive
                                      cell-area weights

  `-m`, `--num-modes`                 Number of modes per frequency to
                                      save and plot; default `5`

  `--plot-freqs`                      One or more frequencies \[Hz\] for
                                      mode plots

  `--memory-limit`                    Fourier-realization memory
                                      threshold in GB; default `4.0`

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
  `-p`, `--mode-dir`                  Required directory containing saved
                                      SPOD result files

  `-fr`, `--freqs`                    Requested frequencies \[Hz\];
                                      defaults to detected leading-mode
                                      peaks

  `-m`, `--num-modes`                 Number of modes to draw

  `-o`, `--output-dir`                Directory for selected figures and
                                      `.npy` mode arrays

  `--dpi`                             Figure resolution; default `300`

  `--show`                            Display figures even when saving
  -----------------------------------------------------------------------

## Output files

The `save` command writes results into the component output directory.

  --------------------------------------------------------------------------------------------
  file                                contents
  ----------------------------------- --------------------------------------------------------
  `SPOD_modes.npy`                    Complex SPOD modes, shape `[n_freq, N, n_modes]`

  `SPOD_mean.npy`                     Removed temporal mean, shape `[N]`

  `SPOD_spectrum.npz`                 `frequency`, `eigenvalues`, `eigenvalues_lower`,
                                      `eigenvalues_upper` and `weights`

  `SPOD_info.npz`                     Grid dimensions, flattening order, time step, component,
                                      Welch settings, correction, confidence, number of
                                      snapshots/points and number of modes

  `SPOD_spectrum.csv`                 Frequency, retained modal eigenvalues, total eigenvalue
                                      sum, leading-mode confidence bounds and leading-mode
                                      energy fraction

  `SPOD_spectrum.png`                 Modal energy spectra, leading-mode confidence band and
                                      sum of modal energies (PSD)

  `SPOD_low_rank.png`                 Low-rank measure
                                      (`\lambda`{=tex}\_1/`\sum`{=tex}\_k`\lambda`{=tex}\_k)
                                      versus frequency

  `SPOD_mode<k>_f<f>Hz.png`           Real part of mode `k` at a selected frequency
  --------------------------------------------------------------------------------------------

The mode array is complex-valued. The plotted mode image shows its real
part. When `replot` is called with an output directory, it also saves
each selected complex mode as a `.npy` file alongside its `.png` figure.
With known grid dimensions, the saved `.npy` mode is reshaped to
`(nx, ny)`; otherwise it remains a one-dimensional spatial vector.

The spectrum archive stores the full calculated eigenvalue spectrum at
all frequency bins, while `SPOD_modes.npy` stores only the requested
number of leading modes at each frequency.

## Python API

The main class is `modeflow.spod.SpectralPOD`. The same class is also
available as `modeflow.spod.SPOD` and is exported from the package.

``` python
from modeflow.spod import SpectralPOD

spod = SpectralPOD(
    source="piv_data.npz",
    dt=0.001,
    component="U",
    nfft=256,
    novlp=128,
    window="hamming",
    num_modes=4,
)

spod.fit()
```

To save results and figures:

``` python
from modeflow.spod import SpectralPOD

spod = SpectralPOD(
    source="piv_data.npz",
    dt=0.001,
    component="U",
    nfft=256,
    novlp=128,
    window="hamming",
    correction="amplitude",
    num_modes=4,
    confidence=0.99,
    ddof=1,
    dx=1.0,
    dy=1.0,
    target_dir="results",
    save_results=True,
    dpi=300,
    progress=True,
)

spod.fit()
print(model.out_dir)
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

  `nfft`                              Welch block length; default is
                                      automatically selected

  `novlp`                             Overlap between blocks; default is
                                      50% of `nfft`

  `window`                            `hamming`, `hann` or `rect`;
                                      default `hamming`

  `correction`                        `amplitude` or `energy`; default
                                      `amplitude`

  `num_modes`                         Number of modes retained per
                                      frequency; default `4` in the
                                      Python API

  `confidence`                        Confidence level for eigenvalue
                                      bounds; default `0.99`

  `ddof`                              CSD normalization, `1` or `0`;
                                      default `1`

  `dx`, `dy`                          Grid spacing; defaults `1.0`

  `weights`                           Optional path to a `.npy` array of
                                      cell-area weights

  `dim`                               Optional `(nx, ny)` grid dimensions

  `order`                             `C` or `F` flattening order;
                                      default `C`

  `plot_freqs`                        Optional list of frequencies \[Hz\]
                                      for mode plots

  `memory_limit`                      Threshold in GB for storing Fourier
                                      realizations on disk; default `4.0`

  `target_dir`                        Parent output directory; required
                                      when `save_results=True`

  `visualize`                         Display figures interactively

  `save_results`                      Save arrays, CSV and figures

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
  `dim`                               Spatial grid dimensions, or `None`
                                      if unavailable

  `n_points`                          Number of flattened spatial points

  `nt`                                Number of input snapshots

  `nfft`                              Resolved Welch block length

  `novlp`                             Resolved block overlap

  `nblk`                              Number of Welch blocks

  `nf`                                Number of non-negative frequency
                                      bins

  `freq`                              Frequency vector \[Hz\]

  `mean`                              Removed temporal mean, shape `[N]`

  `weights`                           Spatial weights used in the inner
                                      product

  `lam`                               SPOD eigenvalues, shape
                                      `[n_freq, nblk]`

  `lam_lo`, `lam_hi`                  Lower and upper eigenvalue
                                      confidence bounds

  `modes`                             Complex SPOD modes, shape
                                      `[n_freq, N, num_modes]`

  `parseval`                          Sum of all SPOD eigenvalues divided
                                      by the weighted total variance

  `a_w`                               Applied window correction factor

  `out_dir`                           Output directory when saving is
                                      enabled
  -----------------------------------------------------------------------

The class provides `load_data()`, `_resolve_parameters()`, `compute()`,
`plot_spectrum()`, `plot_modes()`, `fit()` and the static method
`replot()`.

### Replot through the Python API

``` python
from modeflow.spod import SpectralPOD

SpectralPOD.replot(
    "results/piv_data_YYYYMMDD/U",
    freqs=[12.5, 25.0],
    num_modes=3,
    output_dir="selected_modes",
    dpi=300,
    progress=True,
)
```

`freqs` and `num_modes` may be omitted. If `freqs` is omitted, the
leading-mode spectral peaks are selected. The method maps each requested
frequency to the nearest saved frequency bin.

## Practical checks and limitations

-   Confirm that input arrays have shape `[N, Nt]`, with grid points in
    rows and time snapshots in columns.
-   Use the correct `dt`; it determines the sampling frequency, Nyquist
    frequency and frequency-bin spacing.
-   Confirm that `dim[0] * dim[1]` equals `N` when supplying spatial
    dimensions.
-   Match `order` to the original flattening convention. The `.mat`
    extension alone does not determine the flattening order.
-   Choose `nfft` so that at least two Welch blocks are available.
    Increasing `nfft` improves frequency resolution but reduces the
    number of blocks.
-   Interpret eigenvalue levels in the context of the selected window
    correction and `ddof`.
-   Spatial weights must be finite and strictly positive. A supplied
    weights file overrides `dx` and `dy`.
-   For very large Fourier-realization arrays, the disk-backed path uses
    temporary storage. Ensure sufficient free disk space.
-   The temporal mean is removed before spectral estimation and is saved
    separately as `SPOD_mean.npy`.
-   The output modes are complex. The PNG figures display their real
    parts; phase information remains in `SPOD_modes.npy`.
-   `replot` requires `SPOD_modes.npy`, `SPOD_spectrum.npz` and
    `SPOD_info.npz` in the specified result directory.

The implementation validates the input file, component, time step, Welch
parameters, window, correction, confidence level, `ddof`, spatial
dimensions, flattening order, weights and memory limit. It requires at
least two complete Welch blocks.

## Reference

-   P. J. Schmidt and C. Colonius, "Guide to Spectral Proper Orthogonal
    Decomposition," *AIAA Journal*, 58(3), 1023--1033 (2020).
    https://doi.org/10.2514/1.J058809
