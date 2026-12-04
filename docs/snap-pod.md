# snap-pod: snapshot POD

Proper orthogonal decomposition by the **method of snapshots** (Sirovich 1987): instead of an SVD of the
`[N, Nt]` data matrix, the small `Nt x Nt` correlation matrix is accumulated block by block and
diagonalised, which is fast and light on memory when `N >> Nt`.

## Algorithm

1. Remove the temporal mean `X' = X - mean_t(X)` (NaN-aware).
2. `C = X'^T X'`, accumulated in float64 over blocks of grid points.
3. Eigen-decomposition `C = V diag(lambda) V^T`; singular values `s = sqrt(lambda)`.
4. Spatial modes `phi_i = X' v_i / s_i` (orthonormal), time coefficients `a_i(t) = s_i v_i(t)`.
5. Optimal rank: smallest `r` with a cumulative energy ratio `>= --energy` (default 0.99).
6. PSD of the leading coefficients (Welch, Hann window, `fs = 1/dt`).

## Commands

| command | purpose |
| --- | --- |
| `snap-pod save` | compute and write all results |
| `snap-pod preview` | compute and show figures, write nothing |
| `snap-pod replot -p POD_modes.npy` | redraw saved modes (needs `-o` or shows them) |
| `snap-pod reconstruct -p POD_modes.npy` | rebuild the data from saved modes with `-k` modes |

Important options: `-i` input, `-c` component, `-t` time step, `-m` modes to plot, `-e` energy target,
`--order`, `--dim`, `-o`, `--dpi`, `--show`, `--no-progress`. `save` always stores at least the
optimal-rank number of modes so that `reconstruct` can rebuild the data.

## Outputs

`POD_modes.npy` `[N, K]`, `POD_coefficients.npy` `[K, Nt]`, `POD_mean.npy` `[N]`, `POD_info.npz`
(`dim`, `order`, `dt`, `component`, optimal rank), `mode_energies.csv`, `psd_result_mode_<i>.csv`,
figures `mode_<i>.png`, `POD_coefficients.png`, `energy_ratio.png`, `POD_energies.png`, `PSD.png`,
`reconstructed_snapshot.png`.
