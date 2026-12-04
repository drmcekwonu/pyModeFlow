# spod: spectral POD with Welch's method

Implements the SPOD-Welch algorithm of [Schmidt & Colonius (2020)](https://doi.org/10.2514/1.J058809).
Equation numbers refer to that paper.

## Algorithm

| step | formula | in `spod` |
| --- | --- | --- |
| centre | `q' = q - mean_t(q)` | temporal mean removed (saved as `SPOD_mean.npy`) |
| blocks | `N_blk = floor((Nt - N_ovlp)/(N_FFT - N_ovlp))` (28) | `--nfft`, `--novlp` |
| window | `w(j) = 0.54 - 0.46 cos(2 pi j/(N_FFT-1))` (29); `a_w = N_FFT/sum(w)` (30) | `--window`, `--window-correction` |
| DFT | `q^(k)(f_m) = (a_w/N_FFT) sum_j w_j q_j e^{-i 2 pi j m/N_FFT}` (18) | `scipy.fft.rfft`, `f >= 0` for real data |
| CSD | `C^ = Q^ Q^H/(N_blk - 1)` (21) | `--ddof 1` (default) or `0` for `1/N_blk` |
| eigenproblem | `(1/(N_blk-1)) Q^H W Q^ Psi = Psi Lambda`, `Phi = Q^ Psi` (17, 23) | method of snapshots, `N_blk x N_blk` per frequency |
| confidence | `[2 N_blk lambda/chi2(1-a/2), 2 N_blk lambda/chi2(a/2)]` (31) | `--confidence` (default 0.99) |
| norm `W` | variance, weighted 2-norm (Sec. III.B) | `--dx --dy` (cell area) or `--weights file.npy` |

Modes are scaled so that `Phi^H W Phi = I`; their arbitrary phase is fixed so that the largest element is
real and positive. Energies at `0 < f < f_max` are doubled (negative frequencies folded onto positive ones).

## Choosing the spectral-estimation parameters (Sec. III.C)

```
f_s = 1/dt        f_max = f_s/2        T_block = N_FFT dt        df = 1/T_block = f_s/N_FFT
```

- **Bias vs. variance.** A larger `N_FFT` gives finer bins (less leakage) but fewer blocks, so a noisier
  spectrum. The run prints `N_FFT`, `N_blk`, `df`, `f_max`. Look at the confidence band of `SPOD_spectrum.png`.
- **Overlap.** 50 % (default) is the accepted best practice; more overlap only adds dependent blocks.
- **Default `N_FFT`.** The largest power of two `<= Nt/16`; pass `--nfft` to choose.
- **Window.** Hamming reduces leakage; the amplitude correction `a_w` (Eq. 30) keeps tonal peaks at their
  true amplitude (the eigenvalues then sum to the window's noise bandwidth times the variance, 1.36 for
  Hamming). `--window-correction energy` makes them sum to the variance.
- **Few blocks.** `--ddof 1` (paper) makes eigenvalues larger by `N_blk/(N_blk-1)` than Welch's PSD; use
  `--ddof 0` when `N_blk` is small and you compare energies with a PSD.
- **Large data.** If the Fourier realizations exceed `--memory-limit` GB they are stored on disk and read back one
  frequency at a time (Sec. III.C.4).

## Commands and outputs

| command | purpose |
| --- | --- |
| `spod save` | compute and write all results |
| `spod preview` | compute and show figures, write nothing |
| `spod replot -p <dir> --freqs F ... -o DIR` | redraw modes at chosen frequencies and save them as `.png` and `.npy` |

Files: `SPOD_spectrum.png`, `SPOD_low_rank.png`, `SPOD_mode<k>_f<f>Hz.png`, `SPOD_modes.npy`
`[n_freq, N, n_modes]`, `SPOD_spectrum.npz` (frequency, eigenvalues, confidence bounds), `SPOD_spectrum.csv`,
`SPOD_mean.npy`, `SPOD_info.npz`.
