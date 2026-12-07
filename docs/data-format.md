# Data format

## Files

A `.npz` (NumPy) `pip install "pymodeflow` or `.mat` (MATLAB, v5/v7; v7.3 with `pip install "pymodeflow[mat73]"`) file with

| variable | content |
| --- | --- |
| `U`, `V`, `W`, `Vmag` | the velocity components that exist in your measurement; names are matched case-insensitively (`u` works) |
| `dim` | optional, `[nx, ny]`; can be given on the command line with `--dim NX NY` |

Pick one component per run with `-c U|V|W|Vmag`.  schlieren image data can also be extracted as pixels flattened in 2D `(nx*ny, Nt)` and named `Vmag`
Asking for a component that is not in the file gives an error that lists the components that are.

## Matrix shape

Each component is a matrix `X` of shape **`[N, Nt]`**:

- rows: `N = nx * ny` flattened grid points
- columns: `Nt` time snapshots, `dt` seconds apart (the tools need the time step: `-t/--dt`)

``` python
# U_field has shape (nx, ny, nt)
X = U_field.reshape(nx * ny, nt)                  # C order (default of spod, snap_pod and dmd)
X = U_field.reshape(nx * ny, nt, order="F")       # F order (MATLAB U(:)); use --order F
np.savez("piv_data.npz", U=X, dim=[nx, ny])
```
or for images:

``` python
# Vmag_field has shape (nx, ny, nt)                 # pixels of image (2D) in time
X = Vmag_field.reshape(nx * ny, nt)                 
np.savez("pixel_data.npz", Vmag=X, dim=[nx, ny])
```


## Flatten order

`--order C` (row-major, NumPy `reshape(-1)`) or `--order F` (column-major, MATLAB `U(:)`) says how each
`[nx, ny]` field was flattened into a column. **It only affects how modes are folded back into 2D
images**, never the POD/SPOD numbers. If mode images look scrambled, try the other order.
`snap-pod`, `dmd` and `spod` defaults to `C`.

## Missing values

NaNs (masked regions) are replaced by zero after the temporal mean has been removed, with a warning.

## Output layout

``` text
<output-dir>/<input-file-stem>_<YYYYMMDD>/<component>/
```

The folder is created only after the data have been read and the computation has succeeded.
