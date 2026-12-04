"""Spectral Proper Orthogonal Decomposition (SPOD) of time-resolved data.

Implements the SPOD-Welch algorithm of Schmidt & Colonius, "Guide to Spectral Proper
Orthogonal Decomposition", AIAA Journal 58(3), 2020 (equation numbers below refer to
that paper).

Input data
----------
A .npz or .mat file holding the velocity components U, V, W (and/or Vmag) of a
time-resolved PIV measurement and, optionally, dim = [nx, ny]. Every component is a
matrix Q of shape [N, Nt]:

    N  = nx * ny   flattened grid points (rows), the M degrees of freedom of the paper
    Nt             number of equally spaced time snapshots (columns), dt apart

so Q[:, k] is the field at snapshot k flattened in C order (row-major) by default, or
in F order (column-major, MATLAB U(:)) with --order F. `dim` and the order are only
used to fold the modes back into 2D (nx, ny) images.

Algorithm (Sec. III)
----------------------------
  1. q' = q - mean_t(q)             the data must be centred (fluctuations)
  2. Welch segmentation             N_blk = floor((Nt - N_ovlp)/(N_FFT - N_ovlp))
     block k holds snapshots [k (N_FFT - N_ovlp), k (N_FFT - N_ovlp) + N_FFT)
  3. window                         Hamming w(j) = 0.54 - 0.46 cos(2 pi j/(N_FFT-1))
     correction a_w = N_FFT / sum(w)
  4. DFT in time of every block     q^(k)(f_m) = (a_w / N_FFT) sum_j w_j q_j e^(-i2 pi jm/N_FFT)
     f_m = m f_s / N_FFT, m = 0..N_FFT/2 (real data: only f >= 0), df = 1/(N_FFT dt)
  5. for every frequency: data matrix Q^ = [q^(1) ... q^(N_blk)]  (N x N_blk)
     sample CSD C^ = Q^ Q^H / (N_blk - 1)
     (Welch's PSD divides by N_blk instead; --ddof 0 selects that, the eigenvalues are
      then smaller by the factor (N_blk - 1)/N_blk, which matters for few blocks)
     method of snapshots, since N >> N_blk:
        (1/(N_blk-1)) Q^H W Q^ Psi = Psi Lambda,   Phi = Q^ Psi
     modes are scaled so that Phi^H W Phi = I
  6. 99 % confidence bounds of the eigenvalues (chi-squared, 2 N_blk dof)

Results (every figure is a separate file):
  SPOD_spectrum.png    energy lambda_k(f) of every mode, PSD (their sum), confidence bounds
  SPOD_low_rank.png    low-rank measure lambda_1/sum(lambda)
  SPOD_mode<k>_f<f>Hz.png   real part of mode k at frequency f, a 2D (nx, ny) image
  SPOD_modes.npy, SPOD_spectrum.npz/.csv, SPOD_mean.npy, SPOD_info.npz

Sub-commands
------------
save     run the SPOD and WRITE all results (arrays, CSV, figures)
preview  run the SPOD and only DISPLAY figures (nothing is written)
replot   redraw the modes of a saved SPOD at chosen frequencies
"""

from __future__ import annotations

import argparse
import shutil
import tempfile
from datetime import date
from pathlib import Path
from time import perf_counter

import matplotlib.pyplot as plt
import numpy as np
import scipy.fft as sfft
from scipy.signal import find_peaks
from scipy.signal import windows as swin
from scipy.stats import chi2

from ._common import COMPONENTS, FONT, __version__, read_component
from ._common import bar as _bar
from ._common import check_dim as _check_dim
from ._common import component_type as _component
from ._common import order_type as _order
from ._common import save_figs as _save_figs
from ._common import unflatten as _unflatten

__all__ = ["SpectralPOD", "SPOD"]

WINDOWS = ("hamming", "hann", "rect")


def _make_window(name, nfft):
    """Window of Eq. (29) (symmetric, denominator N_FFT - 1) and its correction factors."""
    if name == "hamming":
        w = swin.hamming(nfft, sym=True)      # 0.54 - 0.46 cos(2 pi j/(N_FFT-1))
    elif name == "hann":
        w = swin.hann(nfft, sym=True)
    elif name == "rect":
        w = np.ones(nfft)
    else:
        raise ValueError(f"window must be one of {WINDOWS}")
    a_amp = nfft / w.sum()
    a_energy = np.sqrt(nfft / np.sum(w ** 2))  # energy-preserving alternative
    return w, a_amp, a_energy


def _auto_nfft(nt):
    """Largest power of two <= Nt/16 (>= 8): many blocks, power of 2 for the FFT."""
    n = 8
    while 2 * n <= nt // 16:
        n *= 2
    return min(n, nt)


def _select_peaks(freq, lam1, n_peaks=3):
    """Indices of the strongest peaks of the leading-mode spectrum (f > 0).

    A peak must stand out by a factor of ~3 (prominence 0.5 in log10) above its
    surroundings, which skips the small ripples of a broadband spectrum.
    """
    if len(freq) < 2:
        return [0]
    body = np.maximum(lam1[1:], 1e-300)
    pk, _ = find_peaks(np.log10(body), prominence=0.5)
    if len(pk) == 0:
        pk = np.array([int(np.argmax(body))])
    pk = pk[np.argsort(-body[pk])][:n_peaks] + 1
    return sorted(int(i) for i in pk)


class SpectralPOD:
    """Spectral POD of one velocity component with Welch's method.

    Args:
        source (str): .npz or .mat file with U, V, W, Vmag, each [N, Nt] (N = nx*ny rows,
            Nt snapshots as columns)
        dt (float): Time step between snapshots [s]
        component (str): One of "U", "V", "W", "Vmag"
        nfft (int): Snapshots per block N_FFT (default: largest power of two <= Nt/16)
        novlp (int): Overlapping snapshots N_ovlp (default: N_FFT/2, i.e. 50 %)
        window (str): "hamming" (default), "hann" or "rect"
        correction (str): "amplitude" a_w = N_FFT/sum(w) (paper, Eq. 30) or "energy"
            a_w = sqrt(N_FFT/sum(w^2)), which makes the eigenvalues sum to the variance
        num_modes (int): Number of modes per frequency that are stored and plotted
        confidence (float): Confidence level of the eigenvalue bounds, e.g. 0.99
        ddof (int): CSD normalisation 1/(N_blk - ddof): 1 is Eq. (21) of the paper (default),
            0 is the 1/N_blk of Welch's PSD estimate
        dx, dy (float): Grid spacing; the weight of every point is the cell area dx*dy
            (weighted 2-norm, Sec. III.B). 1 x 1 gives the plain variance norm W = I
        weights (str): Optional .npy file with the cell areas, [N] or [nx, ny]; overrides dx, dy
        dim (tuple): Grid size (nx, ny); the file's `dim` is used if this is None
        order (str): Flatten order of each field: "C" row-major (default) or "F" (MATLAB)
        plot_freqs (list): Frequencies [Hz] whose modes are drawn (default: spectral peaks)
        memory_limit (float): If the Fourier realizations exceed this size [GB] they are
            kept on disk and read back frequency by frequency (Sec. III.C.4)
        target_dir (str): Output directory (required when save_results). Results go to
            <target_dir>/<filename>_<YYYYMMDD>/<component>, <filename> = stem of the input
        visualize (bool): Display figures interactively
        save_results (bool): Write arrays, CSV and figures
        dpi (int): Resolution of saved figures
        progress (bool): Show tqdm progress bars
    """

    def __init__(self,
                 source,
                 dt,
                 component="U",
                 nfft=None,
                 novlp=None,
                 window="hamming",
                 correction="amplitude",
                 num_modes=4,
                 confidence=0.99,
                 ddof=1,
                 dx=1.0,
                 dy=1.0,
                 weights=None,
                 dim=None,
                 order="C",
                 plot_freqs=None,
                 memory_limit=4.0,
                 target_dir=None,
                 visualize=False,
                 save_results=False,
                 dpi=300,
                 progress=True):

        if component not in COMPONENTS:
            raise ValueError(f"component must be one of {COMPONENTS}")
        if dt <= 0:
            raise ValueError("dt must be > 0")
        if nfft is not None and nfft < 2:
            raise ValueError("nfft must be >= 2")
        if novlp is not None and novlp < 0:
            raise ValueError("novlp must be >= 0")
        if window not in WINDOWS:
            raise ValueError(f"window must be one of {WINDOWS}")
        if correction not in ("amplitude", "energy"):
            raise ValueError("correction must be 'amplitude' or 'energy'")
        if num_modes < 1:
            raise ValueError("num_modes must be >= 1")
        if not 0.0 < confidence < 1.0:
            raise ValueError("confidence must be between 0 and 1")
        if ddof not in (0, 1):
            raise ValueError("ddof must be 0 or 1")
        if dx <= 0 or dy <= 0:
            raise ValueError("dx and dy must be > 0")
        if order not in ("C", "F"):
            raise ValueError("order must be 'C' or 'F'")
        if memory_limit <= 0:
            raise ValueError("memory_limit must be > 0")
        if dpi < 1:
            raise ValueError("dpi must be >= 1")
        if save_results and target_dir is None:
            raise ValueError("target_dir is required when saving results")

        self.source = Path(source)
        if not self.source.is_file():
            raise FileNotFoundError(f"Input file not found: {self.source}")

        if self.source.suffix.lower() not in (".npz", ".mat"):
            raise ValueError("Input must be a .npz or .mat file")

        self.weights_path = Path(weights) if weights is not None else None
        if self.weights_path is not None and not self.weights_path.is_file():
            raise FileNotFoundError(f"Weights file not found: {self.weights_path}")

        self.component = component
        self.dt = dt
        self.nfft_arg = nfft
        self.novlp_arg = novlp
        self.window_name = window
        self.correction = correction
        self.num_modes = num_modes
        self.confidence = confidence
        self.ddof = ddof
        self.dx = dx
        self.dy = dy
        self._dim_arg = _check_dim(dim) if dim is not None else None
        self.order = order
        self.plot_freqs = None if plot_freqs is None else [float(f) for f in plot_freqs]
        self.memory_limit = float(memory_limit)
        self.visualize = visualize
        self.save_results = save_results
        self.dpi = dpi
        self.progress = progress

        self.out_dir = None
        if save_results:
            self.out_dir = Path(target_dir) / f"{self.source.stem}_{date.today():%Y%m%d}/{component}"

        # filled by compute()
        self.dim = self.n_points = self.nt = None
        self.nfft = self.novlp = self.nblk = self.nf = None
        self.freq = self.window = self.a_w = self.weights = self.mean = None
        self.lam = self.lam_lo = self.lam_hi = self.modes = None
        self.parseval = None

    def _pbar(self, iterable, desc, unit="it"):
        return _bar(iterable, desc, unit, self.progress)

    def load_data(self):
        """Load the selected component as a float32 matrix of shape [N, Nt]."""
        print(f"Loading '{self.component}' from {self.source.name} ...")
        arr, file_dim = read_component(self.source, self.component)

        arr = np.squeeze(np.asarray(arr))
        if arr.dtype.kind not in "fiu":
            raise ValueError(f"Velocity data must be numeric, got dtype {arr.dtype}")
        if arr.ndim != 2:
            raise ValueError(f"Expected a matrix of shape [N, Nt] with N = nx*ny grid points "
                             f"(rows) and Nt time snapshots (columns), got {arr.shape}")
        N, nt = arr.shape

        fdim = _check_dim(file_dim) if file_dim is not None else None
        if self._dim_arg is not None:
            self.dim = self._dim_arg
            if fdim is not None and fdim != self.dim:
                print(f"Warning: --dim {list(self.dim)} overrides dim {list(fdim)} in the file.")
        else:
            self.dim = fdim
        if self.dim is not None and self.dim[0] * self.dim[1] != N:
            raise ValueError(f"dim {list(self.dim)} does not match the N = {N} rows of the data "
                             f"(shape {arr.shape}); the data must be [N, Nt] with N = nx*ny")
        if self.dim is None:
            print("No grid size (dim) available: modes will be drawn as 1D profiles.")

        if self.dim is None and N < nt:
            print(f"Note: the input must be [N, Nt] with N = nx*ny grid points in rows and Nt time "
                  f"snapshots in columns; here N = {N} and Nt = {nt}.")
        self.n_points = N
        self.nt = nt
        return np.asarray(arr, dtype=np.float32)

    def _make_weights(self, n_points):
        """Weight of every grid point (cell area): the diagonal of W in Sec. III.B."""
        if self.weights_path is None:
            return np.full(n_points, self.dx * self.dy)

        w = np.load(self.weights_path)
        if w.ndim == 2:
            if self.dim is None or w.shape != tuple(self.dim):
                raise ValueError(f"A 2D weights file must have shape (nx, ny) = {self.dim}, "
                                 f"got {w.shape}")
            w = w.reshape(-1, order=self.order)
        if w.ndim != 1 or w.size != n_points:
            raise ValueError(f"Weights must have {n_points} values, got shape {w.shape}")
        w = w.astype(np.float64)
        if not (np.all(np.isfinite(w)) and np.all(w > 0)):
            raise ValueError("Weights must be positive and finite")
        return w

    def _resolve_parameters(self, nt):
        """Welch parameters N_FFT, N_ovlp and the number of blocks, Eq. (28)."""
        nfft = self.nfft_arg if self.nfft_arg is not None else _auto_nfft(nt)
        if nfft > nt:
            raise ValueError(f"nfft = {nfft} is larger than the number of snapshots Nt = {nt}")

        novlp = self.novlp_arg if self.novlp_arg is not None else nfft // 2
        if novlp >= nfft:
            raise ValueError(f"novlp = {novlp} must be smaller than nfft = {nfft}")

        nblk = (nt - novlp) // (nfft - novlp)
        if nblk < 2:
            raise ValueError(f"Only {nblk} block(s) with nfft = {nfft}, novlp = {novlp} and "
                             f"Nt = {nt}; at least 2 are needed. Use a smaller nfft.")

        self.nfft = nfft
        self.novlp = novlp
        self.nblk = nblk
        self.nf = nfft // 2 + 1
        self.freq = sfft.rfftfreq(nfft, d=self.dt)

    def compute(self):
        """SPOD-Welch: blocks -> windowed DFT -> CSD by the method of snapshots, per frequency."""
        arr = self.load_data()
        M, nt = arr.shape
        self._resolve_parameters(nt)
        self.weights = w = self._make_weights(M)
        nfft, novlp, nblk, nf = self.nfft, self.novlp, self.nblk, self.nf
        nm = min(self.num_modes, nblk)

        # window and its correction factor
        win, a_amp, a_energy = _make_window(self.window_name, nfft)
        self.window = win
        self.a_w = a_amp if self.correction == "amplitude" else a_energy
        print(f"\nWelch parameters: Nt = {nt}, N_FFT = {nfft}, N_ovlp = {novlp} "
              f"({100 * novlp / nfft:.0f} %), Number of blocks = {nblk}")
        print(f"fs = {1 / self.dt:.6g} Hz, f_max = {0.5 / self.dt:.6g} Hz, "
              f"T_block = {nfft * self.dt:.6g} s, df = {1 / (nfft * self.dt):.6g} Hz, "
              f"{nf} frequencies")
        print(f"window = {self.window_name}, a_w = {self.a_w:.4f} ({self.correction} correction), "
              f"{M} grid points, {nm} modes kept per frequency\n")

        # Center the data (fluctuations); time-major copy so that blocks are contiguous
        has_nan = bool(np.isnan(arr).any())
        if has_nan:
            print("Warning: NaNs found in the data; they are set to zero after mean removal.")
            with np.errstate(all="ignore"):
                mean = np.nan_to_num(np.nanmean(arr, axis=1, dtype=np.float64))
        else:
            mean = arr.mean(axis=1, dtype=np.float32)
        self.mean = mean
        Q = np.ascontiguousarray(arr.T)             # (Nt, N)
        del arr
        Q -= self.mean
        if has_nan:
            np.nan_to_num(Q, copy=False)

        # total variance <q, q> = mean_t q^T W q, used as a Parseval check
        var = 0.0
        for lo in range(0, nt, 64):
            var += float(((Q[lo:lo + 64].astype(np.float64) ** 2) @ w).sum())
        var /= nt

        # Welch blocks and their windowed Fourier transforms
        size_gb = nblk * nf * M * 8 / 1e9
        tmp = None
        if size_gb > self.memory_limit:
            tmp = Path(tempfile.mkdtemp(prefix="spod_"))
            print(f"Fourier realizations need {size_gb:.2f} GB (> {self.memory_limit:g} GB): "
                  f"storing them on disk ({tmp}) and reading them frequency by frequency.")
            Qhat = np.lib.format.open_memmap(tmp / "Qhat.npy", mode="w+",
                                             dtype=np.complex64, shape=(nblk, nf, M))
        else:
            Qhat = np.empty((nblk, nf, M), dtype=np.complex64)
        try:
            step = nfft - novlp
            win = win.astype(np.float32)[:, None]
            scale = self.a_w / nfft
            for k in self._pbar(range(nblk), "Fourier transform of blocks", "blk"):
                blk = Q[k * step:k * step + nfft] * win          # (N_FFT, N)
                Qhat[k] = (sfft.rfft(blk, axis=0) * scale).astype(np.complex64)
            del Q

            # compute SPOD one frequency at a time
            fold = np.ones(nf)                       # real data: negative frequencies are
            fold[1:] = 2.0                           # folded onto the positive ones
            if nfft % 2 == 0:
                fold[-1] = 1.0                       # Nyquist bin is not doubled
            lam = np.zeros((nf, nblk))
            modes = np.zeros((nf, M, nm), dtype=np.complex64)
            w = w.astype(np.float32)
            dn = nblk - self.ddof
            for j in self._pbar(range(nf), "SPOD, one frequency at a time", "freq"):
                A = np.asarray(Qhat[:, j, :])                       # (N_blk, N), rows = q^(k)
                K = ((A.conj() * w) @ A.T) / dn                   # Q^H W Q^ / (N_blk - ddof)
                ev, psi = np.linalg.eigh(K.astype(np.complex128))   # Hermitian eigenproblem
                ev = np.clip(ev[::-1], 0.0, None)
                psi = psi[:, ::-1]
                lam[j] = ev * fold[j]
                good = ev[:nm] > 1e-14 * max(ev[0], np.finfo(float).tiny)
                phi = psi[:, :nm].T.astype(np.complex64) @ A        # (nm, N): Phi = Q^ Psi
                norm = np.sqrt(dn * np.where(good, ev[:nm], 1.0))
                phi = phi / norm[:, None].astype(np.float32)        # Phi^H W Phi = I
                phi[~good] = 0.0
                # eigenvectors are defined up to a phase: largest element real and positive
                kmax = np.argmax(np.abs(phi), axis=1)
                ph = phi[np.arange(nm), kmax]
                ph = np.where(np.abs(ph) > 0, ph / np.maximum(np.abs(ph), 1e-30), 1.0)
                modes[j] = (phi / ph[:, None]).T
        finally:
            if tmp is not None:
                del Qhat
                shutil.rmtree(tmp, ignore_errors=True)

        self.lam, self.modes = lam, modes

        # confidence bounds of the eigenvalues
        alpha = 1.0 - self.confidence
        dof = 2 * nblk
        self.lam_lo = dof * lam / chi2.ppf(1.0 - alpha / 2.0, dof)
        self.lam_hi = dof * lam / chi2.ppf(alpha / 2.0, dof)
        self.parseval = float(lam.sum() / var) if var > 0 else np.nan
        print(f"\nSum of all eigenvalues / total variance = {self.parseval:.3f} "
              f"(1 would be an exact Parseval balance; with the amplitude correction a_w the "
              f"expected value is the window's noise bandwidth: "
              f"{nfft * np.sum(win ** 2) / np.sum(win) ** 2:.3f})")

        if self.save_results:
            self.out_dir.mkdir(parents=True, exist_ok=True)
            self._save_results()

    def _save_results(self):
        out, nm = self.out_dir, self.modes.shape[2]
        np.save(out / "SPOD_modes.npy", self.modes)                 # (n_freq, N, n_modes)
        np.save(out / "SPOD_mean.npy", self.mean)                   # (N,)
        np.savez(out / "SPOD_spectrum.npz", frequency=self.freq, eigenvalues=self.lam,
                 eigenvalues_lower=self.lam_lo, eigenvalues_upper=self.lam_hi,
                 weights=self.weights)
        np.savez(out / "SPOD_info.npz",
                 dim=np.array(self.dim if self.dim is not None else (0, 0)),
                 order=self.order, dt=self.dt, component=self.component, nfft=self.nfft,
                 novlp=self.novlp, nblk=self.nblk, window=self.window_name,
                 correction=self.correction, a_w=self.a_w, confidence=self.confidence,
                 ddof=self.ddof,
                 num_snapshots=self.nt, num_points=self.n_points, num_modes=nm)

        total = self.lam.sum(axis=1)
        table = np.column_stack([self.freq, self.lam[:, :nm], total, self.lam_lo[:, 0],
                                 self.lam_hi[:, 0], self.lam[:, 0] / np.maximum(total, 1e-300)])
        head = ("frequency_Hz," + ",".join(f"lambda_{i + 1}" for i in range(nm))
                + ",lambda_total,lambda_1_lower,lambda_1_upper,lambda_1_over_total")
        np.savetxt(out / "SPOD_spectrum.csv", table, delimiter=",", fmt="%.8g", header=head, comments="")

    def _path(self, name):
        return None if self.out_dir is None else self.out_dir / name

    def _mode_frequencies(self):
        """Indices of the frequency bins whose modes are drawn."""
        if self.plot_freqs:
            return sorted({int(np.argmin(np.abs(self.freq - f))) for f in self.plot_freqs})
        return _select_peaks(self.freq, self.lam[:, 0])

    def plot_spectrum(self, marks):
        """SPOD energy spectrum and, as a separate figure, the low-rank measure."""
        f, lam = self.freq[1:], self.lam[1:]
        nm = self.lam.shape[1]
        total = lam.sum(axis=1)

        # SPOD_spectrum.png: energy of every mode, confidence bounds of mode 1, PSD
        fig, ax = plt.subplots(figsize=(9, 6))
        for i in range(1, nm):
            ax.loglog(f, np.maximum(lam[:, i], 1e-300), color="0.7", lw=0.8)
        ax.fill_between(f, np.maximum(self.lam_lo[1:, 0], 1e-300),
                        np.maximum(self.lam_hi[1:, 0], 1e-300), color="tab:blue", alpha=0.25,
                        label=f"{100 * self.confidence:g} % confidence (mode 1)")
        ax.loglog(f, np.maximum(lam[:, 0], 1e-300), color="tab:blue", lw=1.8, label="mode 1")
        ax.loglog(f, np.maximum(total, 1e-300), color="tab:red", lw=1.2, label="PSD (sum of modes)")
        for j in marks:
            ax.axvline(self.freq[j], color="k", ls=":", lw=0.8)
        ax.set_xlabel("Frequency [Hz]", fontdict=FONT)
        ax.set_ylabel("SPOD mode energy", fontdict=FONT)
        ax.set_title(f"SPOD spectrum (N_FFT = {self.nfft}, N_blk = {self.nblk})")
        ax.legend()
        fig.tight_layout()
        _save_figs(fig, self._path("SPOD_spectrum.png"), self.dpi, self.visualize)

        # SPOD_low_rank.png: lambda_1 / sum(lambda), the low-rank measure, with the peak
        # frequencies and the sampling frequency f_s and its Nyquist limit f_max = f_s/2
        fs, fmax = 1.0 / self.dt, 0.5 / self.dt
        ratio = lam[:, 0] / np.maximum(total, 1e-300)

        fig, ax = plt.subplots(figsize=(9, 6))
        ax.semilogx(f, ratio, color="tab:green")
        for j in marks:
            ax.axvline(self.freq[j], color="k", ls=":", lw=0.9)
            ax.plot(self.freq[j], self.lam[j, 0] / max(self.lam[j].sum(), 1e-300), "o", color="k", ms=4)
            ax.annotate(f"{self.freq[j]:.4g} Hz", xy=(self.freq[j], 0.4),
                        xycoords=("data", "axes fraction"), xytext=(-3, -4),
                        textcoords="offset points", rotation=90, ha="right", va="top",
                        fontsize=9)
        for fx, name in ((fmax, r"$f_{max}$"), (fs, r"$f_s$")):   # Nyquist and sampling frequency
            ax.axvline(fx, color="tab:red", ls="--", lw=1.0)
            ax.annotate(f"{name} = {fx:.4g} Hz", xy=(fx, 0.1), xycoords=("data", "axes fraction"),
                        xytext=(-3, 6), textcoords="offset points", rotation=90, ha="right",
                        va="bottom", fontsize=9, color="tab:red")
        ax.set_xlim(f[0] / 1.15, fs * 1.25)
        ax.set_ylim(0, 1.02)
        ax.set_xlabel("Frequency [Hz]", fontdict=FONT)
        ax.set_ylabel(r"$\lambda_1/\sum\lambda$", fontdict=FONT)
        fig.tight_layout()
        _save_figs(fig, self._path("SPOD_low_rank.png"), self.dpi, self.visualize)

    def plot_modes(self, marks):
        """Real part of every stored mode at the chosen frequencies, one figure per mode."""
        nm = self.modes.shape[2]
        jobs = [(j, k) for j in marks for k in range(nm)]
        for j, k in self._pbar(jobs, "Plotting SPOD modes", "mode"):
            _draw_mode(self.modes[j][:, k], self.dim,self.order,
                       self._path(f"SPOD_mode{k + 1}_f{self.freq[j]:.4g}Hz.png"),
                       self.dpi, self.visualize)

    def fit(self):
        t0 = perf_counter()
        print(f"\nSpectral POD of {self.component} ... \n")

        self.compute()
        freqs = self._mode_frequencies()
        print("\nStrongest peaks / selected frequencies of the leading mode:")
        print("   f [Hz]      lambda_1    lambda_2   lambda_1/sum")
        for j in freqs:
            tot = self.lam[j].sum()
            l2 = self.lam[j, 1] if self.lam.shape[1] > 1 else 0.0
            print(f"{self.freq[j]:9.5g} {self.lam[j, 0]:12.5g} {l2:11.5g} "
                  f"{self.lam[j, 0] / max(tot, 1e-300):12.3f}\n")

        self.plot_spectrum(freqs)
        self.plot_modes(freqs)
        msg = f"\nCompleted in {(perf_counter() - t0) / 60:.1f} mins"
        if self.out_dir is not None:
            msg += (f" and results saved in {self.out_dir.resolve()}"
                    f"\nUse the `replot` sub-command to draw the modes at other frequencies.")
        print(msg)

    @staticmethod
    def replot(spod_dir, freqs=None, num_modes=None, output_dir=None, visualize=False, dpi=300, progress=True):
        """Draw the modes of a saved SPOD at the bins nearest to `freqs` [Hz].

        Without `freqs` the strongest peaks of the leading-mode spectrum are used.
        """
        d = Path(spod_dir)
        for name in ("SPOD_modes.npy", "SPOD_spectrum.npz", "SPOD_info.npz"):
            if not (d / name).is_file():
                raise FileNotFoundError(f"{name} not found in {d}")

        if num_modes is not None and num_modes < 1:
            raise ValueError("num_modes must be >= 1")
        modes = np.load(d / "SPOD_modes.npy", mmap_mode="r")

        with np.load(d / "SPOD_spectrum.npz") as spec:
            freq, lam = spec["frequency"], spec["eigenvalues"]

        with np.load(d / "SPOD_info.npz") as info:
            dim = tuple(int(v) for v in info["dim"])
            order, _component = str(info["order"]), str(info["component"])
        dim = None if min(dim) < 1 else dim

        if freqs:
            marks = sorted({int(np.argmin(np.abs(freq - f))) for f in freqs})
        else:
            marks = _select_peaks(freq, lam[:, 0])
        nm = modes.shape[2] if num_modes is None else min(num_modes, modes.shape[2])

        if output_dir is not None:
            Path(output_dir).mkdir(parents=True, exist_ok=True)

        jobs = [(j, k) for j in marks for k in range(nm)]
        for j, k in _bar(jobs, "Plotting SPOD modes", "mode", progress):
            phi = np.asarray(modes[j][:, k])
            if output_dir is None:
                out = None
            else:
                stem = f"SPOD_mode{k + 1}_f_{freq[j]:.4g}Hz"
                output_path = Path(output_dir)
                out = output_path / f"{stem}.png"
                # Preserve the full complex mode, not just the real part shown in the plot.
                mode = phi if dim is None else _unflatten(phi[None, :], dim, order)[0]
                np.save(output_path / f"{stem}.npy", mode)
            _draw_mode(phi, dim, order, out, dpi, visualize)


SPOD = SpectralPOD


def _draw_mode(phi, dim, order, path, dpi, visualize):
    """One figure: real part of one mode phi ([N] vector) at frequency f, as a (nx, ny) image."""
    fig, ax = plt.subplots(figsize=(5, 4))
    if dim is None:
        ax.plot(phi.real)
        ax.set_xlabel("Spatial index")
    else:
        field = _unflatten(phi.real[None, :], dim, order)[0]
        assert field.shape == tuple(dim)
        v = float(np.max(np.abs(field))) or 1.0
        im = ax.imshow(field, cmap="jet", vmin=-v, vmax=v, interpolation="bicubic")
        fig.colorbar(im, ax=ax, fraction=0.04)
        ax.axis("off")
    fig.tight_layout()
    _save_figs(fig, path, dpi, visualize)


EXAMPLES = """examples:
  python spod.py save -i data.npz -c U -o ./results -t 0.001 --nfft 256
  python spod.py save -i data.mat -c V -o ./results -t 0.001 --order F --dx 0.002 --dy 0.002
  python spod.py preview -i data.npz -c U -t 0.001 --nfft 256 --novlp 128 --window hann
  python spod.py replot -p ./results/data_20261129/U --freqs 1.59 0.238 -m 2
  python spod.py replot -p ./results/data_20261129/U --freqs 1.59 0.238 -m 2 -o /modes_selected
"""


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog="spod.py",
        description="Spectral POD (SPOD, Welch's method) of time-resolved data [N, Nt]: "
                    "energy spectrum and modes",
        epilog=EXAMPLES,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("-V", "--version", action="version", version=f"%(prog)s {__version__}")
    sub = parser.add_subparsers(dest="command", required=True, metavar="{save,preview,replot}")

    base = argparse.ArgumentParser(add_help=False)
    base.add_argument("--no-progress", action="store_true", help="Disable tqdm progress bars")

    analysis = argparse.ArgumentParser(add_help=False, parents=[base])

    g = analysis.add_argument_group("data")
    g.add_argument("-i", "--input", required=True,
                   help="Input data file (.npz or .mat) with U, V, W, Vmag, each of shape [N, Nt]: "
                        "N = nx*ny flattened grid points in rows, Nt time snapshots in columns")
    g.add_argument("-c", "--component", type=_component, default="U", metavar="{U,V,W,Vmag}",
                   help="Velocity component to analyse (default: U)")
    g.add_argument("-t", "--dt", type=float, required=True,
                   help="Time step between snapshots [s]; the sampling frequency is 1/dt")
    g.add_argument("--dim", type=int, nargs=2, metavar=("NX", "NY"),
                   help="Grid size, to draw modes as 2D (nx, ny) images (default: `dim` from "
                        "the file; without it modes are drawn as 1D profiles)")
    g.add_argument("--order", type=_order, default="C", metavar="{C,F}",
                   help="Order in which each [nx, ny] field was flattened into a column: "
                        "C = row-major (NumPy, default), F = column-major (MATLAB)")

    s = analysis.add_argument_group("spectral estimation (Welch's method)")
    s.add_argument("--nfft", type=int,
                   help="Snapshots per block, N_FFT; sets df = 1/(N_FFT dt). A power of 2 is "
                        "advisable (default: largest power of 2 <= Nt/16)")
    s.add_argument("--novlp", type=int,
                   help="Overlapping snapshots between blocks, N_ovlp (default: N_FFT/2 = 50 %%)")
    s.add_argument("-win", "--window", choices=WINDOWS, default="hamming",
                   help="Window applied to every block (default: hamming, Eq. 29), `hann`, or `rect`")
    s.add_argument("--window-correction", dest="correction", choices=("amplitude", "energy"),
                   default="amplitude", type=str,
                   help="amplitude: a_w = N_FFT/sum(w) (Eq. 30, default); energy: "
                        "a_w = sqrt(N_FFT/sum(w^2)), so that the eigenvalues sum to the variance")
    s.add_argument("--ddof", type=int, choices=(0, 1), default=1,
                   help="CSD normalisation 1/(N_blk - ddof): 1 = Eq. (21) of the paper (default), "
                        "0 = 1/N_blk as in Welch's PSD")
    s.add_argument("--confidence", type=float, default=0.99,
                   help="Confidence level of the eigenvalue bounds, Eq. (31) (default: 0.99)")

    n = analysis.add_argument_group("norm (weight matrix W) and output")
    n.add_argument("--dx", type=float, default=1.0, help="Grid spacing in x (default: 1)")
    n.add_argument("--dy", type=float, default=1.0,
                   help="Grid spacing in y; the weight of each point is the cell area dx*dy "
                        "(default 1 x 1: plain variance norm W = I)")
    n.add_argument("--weights",
                   help=".npy file with the cell area of every grid point, [N] or [nx, ny] "
                        "(non-uniform grids); overrides --dx/--dy")
    n.add_argument("-m", "--num-modes", type=int, default=5,
                   help="Number of modes per frequency that are stored and plotted (default: 4)")
    n.add_argument("--plot-freqs", type=float, nargs="+", metavar="F",
                   help="Frequencies [Hz] whose modes are drawn (default: the strongest "
                        "peaks of the leading-mode spectrum)")
    n.add_argument("--memory-limit", type=float, default=4.0,
                   help="Fourier realizations larger than this [GB] are kept on disk and read "
                        "back frequency by frequency (default: 4)")

    p_save = sub.add_parser("save", parents=[analysis], help="run the SPOD and save all results",
                            description="Run SPOD and save arrays, CSV and figures.")
    p_save.add_argument("-o", "--output-dir", required=True,
                        help="Output directory; results go to "
                             "<output-dir>/<input-file-stem>_<YYYYMMDD>/<component>")
    p_save.add_argument("--dpi", type=int, default=300,
                        help="Resolution of saved figures (default: 300)")
    p_save.add_argument("--show", action="store_true",
                        help="Also display the figures while saving")

    sub.add_parser("preview", parents=[analysis],
                   help="run the SPOD and only display figures (nothing saved)",
                   description="Run SPOD and display figures. No files are written.")

    p_re = sub.add_parser("replot", parents=[base],
                          help="redraw the modes of a saved SPOD at chosen frequencies",
                          description="Draw the modes stored by `save` at the frequency bins "
                                      "nearest to the requested frequencies.")
    p_re.add_argument("-p", "--mode-dir", required=True,
                      help="Folder written by `save` (contains SPOD_modes.npy, ...)")
    p_re.add_argument("-fr", "--freqs", type=float, nargs="+", metavar="F",
                      help="Frequencies [Hz] (default: the strongest spectral peaks)")
    p_re.add_argument("-m", "--num-modes", type=int, help="Number of modes to draw")
    p_re.add_argument("-o", "--output-dir", help="Save figures here (otherwise display only)")
    p_re.add_argument("--dpi", type=int, default=300)
    p_re.add_argument("--show", action="store_true", help="Display figures even when saving")

    args = parser.parse_args(argv)
    progress = not args.no_progress

    try:
        if args.command == "replot":
            visualize = args.show or args.output_dir is None
            if not visualize:
                plt.switch_backend("Agg")
            SpectralPOD.replot(
                args.mode_dir,
                args.freqs,
                args.num_modes,
                args.output_dir,
                visualize,
                args.dpi,
                progress
            )
            return

        save = args.command == "save"
        visualize = args.show if save else True
        if not visualize:
            plt.switch_backend("Agg")

        SpectralPOD(
            source=args.input,
            dt=args.dt,
            component=args.component,
            nfft=args.nfft,
            novlp=args.novlp,
            window=args.window,
            correction=args.correction,
            num_modes=args.num_modes,
            confidence=args.confidence,
            ddof=args.ddof,
            dx=args.dx,
            dy=args.dy,
            weights=args.weights,
            dim=tuple(args.dim) if args.dim else None,
            order=args.order,
            plot_freqs=args.plot_freqs,
            memory_limit=args.memory_limit,
            target_dir=args.output_dir if save else None,
            visualize=visualize,
            save_results=save,
            dpi=args.dpi if save else 300,
            progress=progress,
        ).fit()
    except (FileNotFoundError, ValueError, OSError) as exc:
        parser.exit(1, f"error: {exc}\n")


if __name__ == "__main__":
    main()
