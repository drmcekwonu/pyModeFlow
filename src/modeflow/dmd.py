#!/usr/bin/env python3
"""Dynamic Mode Decomposition (DMD) of Experimental velocity-field and Image (Qualitative) data.

Input data
----------
A .npz or .mat file holding the velocity components U, V, W (and/or Vmag) and,
optionally, dim = [nx, ny]. Every component is a matrix X of shape [N, Nt]:

    N  = nx * ny   flattened spatial grid (rows)
    Nt             number of time instances (columns)

so X[:, k] is the field at time instance k flattened into a vector of length N.
Each field is flattened in C order (row-major, NumPy `field.reshape(-1)`) by
default; use --order F for MATLAB data (column-major, `U(:)`). `dim` and the order
are only used to fold the modes back into 2D fields of shape (nx, ny) for the
mode images. The data is used as is (no mean removal).

Algorithm (exact DMD; the hand-written notes, Tu et al. 2014, Brunton & Kutz, PyDMD)
-------------------------------------------------------------------------------
  1. X1 = X[:, :-1]               X2 = X[:, 1:]               (X2 ~ A X1)
  2. U, S, V = svd(X1)            economy SVD, r = min(U.shape[1], rank)
  3. Atilde = Ur^H X2 Vr Sr^-1                                (r x r)
  4. [W, D] = eig(Atilde)         lambda = diag(D)
  5. omega = log(lambda) / dt                                 (continuous time)
  6. phi = X2 Vr Sr^-1 W                                      (DMD modes, N x r)
  7. b = phi \\ X[:, 0]                                        (mode amplitudes)
  8. X_dmd(t) = phi @ (b * exp(omega * t))                    (t may extend beyond the data)

Relation to the references: step 6 is the exact DMD of Tu et al. (2014) as in
Brunton & Kutz and PyDMD (exact=True). Tu et al. multiply the modes by 1/lambda,
which only rescales each mode (b absorbs it). `--method projected` gives the
projected modes of Schmid (2010), phi = Ur W. Brunton & Kutz's code computes b
from the low-rank system, b = (W D)^-1 Sr Vr^H[:, 0]; PyDMD and the notes use the
least-squares fit of step 7, as done here.

Results
-------
  DMD modes          DMD_modes.npy [N, r] and DMD_mode_<i>.png (2D, shape (nx, ny))
  time dynamics      DMD_dynamics.npy = b * exp(omega * t), DMD_dynamics.png
  DMD spectra        DMD_eigenvalues.png (lambda plane), DMD_omega.png (omega plane),
                     DMD_spectrum.png (amplitude vs frequency)
  growth/decay rate  Re(omega) [1/s] and frequency Im(omega)/(2 pi) [Hz] in
                     DMD_eigenvalues.csv and DMD_spectrum.npz
  reconstruction     DMD_reconstructed.npy [N, Nt (+ predicted)] (+ a snapshot figure)

Modes are sorted by amplitude |b| * ||phi||, and the arbitrary phase of each
eigenvector is fixed (largest element real and positive). A steady (background / mean-flow)
component appears as a mode with omega ~ 0.

Sub-commands
------------
save         run the DMD and WRITE all results (arrays, CSV, figures, reconstruction)
preview      run the DMD and only DISPLAY figures (nothing is written)
reconstruct  rebuild the data from saved DMD results with all modes, the leading
             modes, a frequency band, or only the background / foreground modes,
             optionally at future times
"""

from __future__ import annotations

import argparse
from datetime import date
from pathlib import Path
from time import perf_counter

import matplotlib.pyplot as plt
import numpy as np

from ._common import COMPONENTS, FONT, __version__, read_component
from ._common import bar as _bar
from ._common import check_dim as _check_dim
from ._common import chunks as _chunks
from ._common import component_type as _component
from ._common import order_type as _order
from ._common import save_figs as _save_figs
from ._common import unflatten as _unflatten

__all__ = ["DMD"]


RANK_TOL = 1e-10
EIG_TOL = 1e-12
BLOCK = 1 << 16


def _with_conjugates(lam, idx):
    """Add the complex-conjugate partner of every selected eigenvalue.

    A real signal needs both members of a conjugate pair; dropping one halves
    the amplitude of that oscillation.
    """
    chosen = set(int(i) for i in idx)
    for j in list(chosen):
        d = np.abs(lam - np.conj(lam[j]))
        k = int(np.argmin(d))
        if d[k] <= 1e-9 * max(1.0, abs(lam[j])):
            chosen.add(k)
    return np.array(sorted(chosen))


def _write_reconstruction(Phi, b, omega, t, out_path, chunk=32, progress=True):
    """Write X_dmd(t) = Re[phi @ (b * exp(omega * t))] as float32 [N, len(t)].

    Done block-by-block over the time axis, so the result never has to fit in
    memory (it is written to a memory-mapped .npy file).
    """
    out_path = Path(out_path)
    if out_path.suffix != ".npy":
        out_path = out_path.with_name(out_path.name + ".npy")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    N, n_out = Phi.shape[0], len(t)
    out = np.lib.format.open_memmap(out_path, mode="w+", dtype=np.float32, shape=(N, n_out))
    for lo, hi in _bar(_chunks(n_out, chunk), "Reconstructing", "blk", progress):
        q_modes = (b[:, None] * np.exp(np.outer(omega, t[lo:hi]))).astype(Phi.dtype)
        out[:, lo:hi] = (Phi @ q_modes).real
    out.flush()
    del out
    return out_path


class DMD:
    """Dynamic Mode Decomposition of one velocity component.

    Args:
        source (str): .npz or .mat file with U, V, W, Vmag, each of shape [N, Nt],
            where N = nx*ny (flattened grid, rows) and Nt = time instances (columns)
        dt (float): Time step between snapshots [s]
        component (str): One of "U", "V", "W", "Vmag"
        rank (int): Truncation rank r = min(U.shape[1], rank); this is also the
            number of DMD modes that are computed, plotted and saved
        method (str): "exact" (phi = X2 Vr Sr^-1 W) or "projected" (phi = Ur W)
        predict (int): Number of extra snapshots to predict beyond the data
        dim (tuple): Grid size (nx, ny), used to draw modes as 2D fields; the
            file's `dim` is used if this is None; without either, modes are
            drawn as 1D profiles
        order (str): How each field was flattened: "C" row-major (default) or
            "F" column-major (MATLAB)
        target_dir (str): Output directory (required when save_results).
            Results go to <target_dir>/<filename>_<YYYYMMDD>/<component>, where
            <filename> is the stem of the input file
        visualize (bool): Display figures interactively
        save_results (bool): Write arrays, CSV, figures and the reconstruction
        dpi (int): Resolution of saved figures
        progress (bool): Show tqdm progress bars
    """

    def __init__(self,
                 source,
                 dt,
                 component="U",
                 rank=50,
                 method="exact",
                 predict=0,
                 dim=None,
                 order="C",
                 target_dir=None,
                 visualize=False,
                 save_results=False,
                 dpi=300,
                 progress=True):

        if component not in COMPONENTS:
            raise ValueError(f"component must be one of {COMPONENTS}")
        if dt <= 0:
            raise ValueError("dt must be > 0")
        if rank < 1:
            raise ValueError("rank must be >= 1")
        if method not in ("exact", "projected"):
            raise ValueError("method must be 'exact' or 'projected'")
        if predict < 0:
            raise ValueError("predict must be >= 0")
        if order not in ("C", "F"):
            raise ValueError("order must be 'C' or 'F'")
        if dpi < 1:
            raise ValueError("dpi must be >= 1")
        if save_results and target_dir is None:
            raise ValueError("target_dir is required when saving results")

        self.source = Path(source)
        if not self.source.is_file():
            raise FileNotFoundError(f"Input file not found: {self.source}")
        if self.source.suffix.lower() not in (".npz", ".mat"):
            raise ValueError("Input must be a .npz or .mat file")

        self.component = component
        self.dt = float(dt)
        self.rank_arg = rank
        self.method = method
        self.predict = predict
        self._dim_arg = _check_dim(dim) if dim is not None else None
        self.order = order
        self.visualize = visualize
        self.save_results = save_results
        self.dpi = dpi
        self.progress = progress

        self.out_dir = None
        if save_results:
            self.out_dir = (Path(target_dir)
                            / f"{self.source.stem}_{date.today():%Y%m%d}" / component)

        # filled by load_data() / compute()
        self.X = self.dim = self.nt = None
        self.lam = self.omega = self.b = self.phi = None
        self.growth = self.freq = self.amp = None
        self.t = self.dynamics = None
        self.r = None

    def _pbar(self, iterable, desc, unit="it"):
        return _bar(iterable, desc, unit, self.progress)

    def load_data(self):
        """Load the selected component as a float64 matrix X of shape [N, Nt].

        Rows: N = nx*ny flattened grid points; columns: Nt time instances.
        """
        print(f"Loading '{self.component}' from {self.source.name} ...")
        arr, file_dim = read_component(self.source, self.component)

        arr = np.squeeze(np.asarray(arr))
        if arr.dtype.kind not in "fiu":
            raise ValueError(f"Velocity data must be numeric, got dtype {arr.dtype}")
        if arr.ndim != 2:
            raise ValueError(f"Expected a matrix of shape [N, Nt] with N = nx*ny grid points "
                             f"(rows) and Nt time instances (columns), got {arr.shape}")
        N, nt = arr.shape
        if nt < 3:
            raise ValueError(f"At least 3 time instances (columns) are needed, found {nt}")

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
        if N < nt:
            print(f"Note: the data has fewer rows (N = {N}) than columns (Nt = {nt}); "
                  "the input must be [N, Nt] with N = nx*ny grid points and Nt time instances.")

        X = arr.astype(np.float32)
        if np.isnan(X).any():
            print("Warning: NaNs found in the data; they are replaced by zero.")
            np.nan_to_num(X, copy=False)
        self.nt = nt
        return X

    def compute(self):
        """Exact DMD following the algorithm in the notes."""
        self.X = self.load_data()
        N, nt, dt = self.X.shape[0], self.nt, self.dt

        # snapshot pairs
        X1 = self.X[:, :-1]
        X2 = self.X[:, 1:]

        # Economy SVD and rank truncation, r = min(U.shape[1], rank)
        U, S, Vh = np.linalg.svd(X1, full_matrices=False)
        r = min(U.shape[1], self.rank_arg)
        r = min(r, int(np.count_nonzero(S > RANK_TOL * S[0])))
        if r == 0:
            raise ValueError("The data is all zeros")
        Ur, Sr, Vr = U[:, :r], S[:r], Vh[:r].conj().T
        print(f"DMD of a [{N} x {nt}] matrix, truncation rank r = {r}")

        # Atilde = Ur^H X2 Vr Sr^-1 and its eigen-decomposition
        Atilde = (Ur.conj().T @ X2 @ Vr) / Sr
        lam, W = np.linalg.eig(Atilde)
        keep = np.abs(lam) > EIG_TOL
        if not keep.all():
            print(f"Dropped {int((~keep).sum())} zero eigenvalue(s).")
        lam, W = lam[keep], W[:, keep]

        # DMD modes, built block-by-block over the rows
        T = (Vr / Sr) @ W if self.method == "exact" else None
        phi = np.empty((N, len(lam)), dtype=complex)
        for lo, hi in self._pbar(_chunks(N, BLOCK), "Computing DMD modes", "blk"):
            phi[lo:hi] = X2[lo:hi] @ T if T is not None else Ur[lo:hi] @ W

        # eigenvectors are only defined up to a complex factor: fix the phase of every
        # mode so that its largest element is real and positive (reproducible modes)
        ph = phi[np.argmax(np.abs(phi), axis=0), np.arange(phi.shape[1])]
        phi = phi / (ph / np.abs(ph))

        # Amplitudes b = phi \ x0 (least squares)
        b = np.linalg.lstsq(phi, self.X[:, 0].astype(complex), rcond=None)[0]
        amp = np.abs(b) * np.linalg.norm(phi, axis=0)
        order = np.argsort(-amp, kind="stable")          # most energetic first
        lam, phi, b, amp = lam[order], phi[:, order], b[order], amp[order]

        self.lam, self.phi, self.b, self.amp = lam, phi, b, amp
        # 5. continuous-time eigenvalues, growth/decay rate and frequency
        self.omega = np.log(lam) / dt
        self.growth = self.omega.real                    # growth (+) / decay (-) rate [1/s]
        self.freq = self.omega.imag / (2.0 * np.pi)      # frequency [Hz]
        self.r = len(lam)

        # 8. time dynamics b * exp(omega * t); t may extend beyond the data (tf)
        self.t = np.arange(nt + self.predict) * dt
        self.dynamics = b[:, None] * np.exp(np.outer(self.omega, self.t))  # [r, Nt + predict]

        if self.save_results:
            self.out_dir.mkdir(parents=True, exist_ok=True)
            self._save_results()

    def _save_results(self):
        out = self.out_dir
        np.save(out / "DMD_modes.npy", self.phi.astype(np.complex64))          # [N, r]
        np.save(out / "DMD_dynamics.npy", self.dynamics.astype(np.complex64))  # [r, Nt + predict]
        period = np.where(self.freq != 0, 1.0 / np.maximum(np.abs(self.freq), 1e-300), np.inf)
        np.savez(out / "DMD_spectrum.npz", lam=self.lam, omega=self.omega,
                 growth_rate=self.growth, frequency=self.freq, amplitude=self.amp,
                 b=self.b, period=period)
        np.savez(out / "DMD_info.npz",
                 dim=np.array(self.dim if self.dim is not None else (0, 0)),
                 order=self.order, dt=self.dt, component=self.component, rank=self.r,
                 num_snapshots=self.nt, predict=self.predict, method=self.method)
        table = np.column_stack([np.arange(1, self.r + 1), self.amp, self.lam.real,
                                 self.lam.imag, np.abs(self.lam), self.growth, self.freq,
                                 period, np.abs(self.b), self.b.real, self.b.imag])
        np.savetxt(out / "DMD_eigenvalues.csv", table, delimiter=",", fmt="%.8g",
                   header="mode,amplitude,lambda_re,lambda_im,abs_lambda,growth_rate [1/s],"
                          "frequency [Hz],period [s],abs_b,b_re,b_im", comments="")

    def _path(self, name):
        return None if self.out_dir is None else self.out_dir / name

    def _label(self, i):
        return f"f = {self.freq[i]:.4g} Hz, growth = {self.growth[i]:.4g} 1/s"

    def plot_modes(self):
        """Real and imaginary part of every DMD mode, as 2D images of shape (nx, ny)."""
        for i in self._pbar(range(self.r), "Plotting DMD modes", "mode"):
            z = self.phi[:, i]
            if self.dim is None:  # no grid size: 1D profile
                fig, ax = plt.subplots(figsize=(9, 6))
                ax.plot(z.real)
                ax.set_xlabel("Spatial index", fontdict=FONT)
            else:
                fields = _unflatten(z.real.reshape(1, -1), self.dim, self.order)
                assert fields.shape[1:] == tuple(self.dim)
                v = float(np.max(np.abs(fields))) or 1.0
                fig = plt.figure(figsize=(8, 6))
                for img in fields:
                    im = plt.imshow(img, cmap="jet", vmin=-v, vmax=v, interpolation="bicubic")
                    fig.colorbar(im, fraction=0.04)
                    plt.title(f"{self._label(i)}")
                    plt.axis("off")
            fig.tight_layout()
            _save_figs(fig, self._path(f"DMD_mode_{i + 1}.png"), self.dpi, self.visualize)

    def plot_dynamics(self):
        """Time dynamics b*exp(omega*t) of all r modes (laid out in a grid)."""
        r = self.r
        ncols = 1 + (r > 6) + (r > 24)
        nrows = -(-r // ncols)
        fig, axes = plt.subplots(nrows, ncols, figsize=(6 * ncols, max(3, 2 * nrows)),
                                 sharex=True, squeeze=False)
        flat = axes.ravel()
        for i in range(r):
            ax = flat[i]
            ax.plot(self.t, self.dynamics[i].real, color=plt.cm.tab10(i % 10))
            if self.predict > 0:
                ax.axvspan(self.t[self.nt - 1], self.t[-1], color="gray", alpha=0.15)
            ax.set_title(f"Mode {i + 1}: {self._label(i)}", fontsize=9)
            ax.set_xlim(self.t[0], self.t[-1])
        for ax in flat[r:]:
            ax.axis("off")
        fig.supylabel(r"Re[$b\cdot e^{\omega t}$]", **FONT)
        fig.supxlabel("Time [s]", **FONT)
        fig.tight_layout()
        _save_figs(fig, self._path("DMD_dynamics.png"), self.dpi, self.visualize)

    def plot_spectra(self):
        """DMD spectra: lambda plane, omega plane, amplitude vs frequency."""
        amp_n = self.amp / self.amp.max()

        # eigenvalues lambda with the unit circle (inside = decaying, outside = growing)
        fig, ax = plt.subplots(figsize=(8, 6))
        th = np.linspace(0, 2 * np.pi, 400)
        ax.plot(np.cos(th), np.sin(th), "k--", lw=1)
        sc = ax.scatter(self.lam.real, self.lam.imag, s=30 + 300 * amp_n,
                        c=self.growth, cmap="coolwarm", edgecolors="k")
        fig.colorbar(sc, ax=ax, label="Growth rate [1/s]", fraction=0.046)
        ax.set_aspect("equal")
        ax.set_xlabel(r"Re($\lambda$)", fontdict=FONT)
        ax.set_ylabel(r"Im($\lambda$)", fontdict=FONT)
        ax.set_title("DMD eigenvalues (size ~ amplitude)")
        fig.tight_layout()
        _save_figs(fig, self._path("DMD_eigs.png"), self.dpi, self.visualize)

        # continuous-time eigenvalues omega = log(lambda)/dt: growth rate vs frequency
        fig, ax = plt.subplots(figsize=(7, 5))
        ax.axvline(0, color="gray", lw=1)
        ax.scatter(self.growth, self.freq, s=30 + 300 * amp_n, c="tab:red", edgecolors="k")
        ax.set_xlabel(r"Growth rate Re($\omega$) [1/s]", fontdict=FONT)
        ax.set_ylabel(r"Frequency Im($\omega$)/2$\pi$ [Hz]", fontdict=FONT)
        ax.set_title(r"DMD eigenvalues in the $\omega$-plane (size ~ amplitude)")
        fig.tight_layout()
        _save_figs(fig, self._path("DMD_omega.png"), self.dpi, self.visualize)

        # amplitude spectrum
        fig, ax = plt.subplots(figsize=(9, 5))
        ax.vlines(self.freq, 0, self.amp, color="tab:blue")
        ax.plot(self.freq, self.amp, "o", color="tab:blue")
        ax.set_xlabel("Frequency [Hz]", fontdict=FONT)
        ax.set_ylabel(r"Amplitude $|b|\,\|\Phi\|$", fontdict=FONT)
        fig.tight_layout()
        _save_figs(fig, self._path("DMD_spectrum.png"), self.dpi, self.visualize)

    def _show_reconstructed(self):
        """Middle snapshot: original vs DMD approximation."""
        idx = self.nt // 2
        orig = self.X[:, idx]
        dmd = (self.phi @ self.dynamics[:, idx]).real
        title = (f"Data at {idx + 1}", "DMD approximation")
        if self.dim is None:
            fig, ax = plt.subplots(figsize=(9, 4))
            ax.plot(orig, label=title[0])
            ax.plot(dmd, "--", label=title[1])
            ax.legend()
            ax.set_xlabel("Spatial index", fontdict=FONT)
        else:
            fields = _unflatten(np.stack([orig, dmd]), self.dim, self.order)
            fig, axes = plt.subplots(1, 2, figsize=(10, 5))
            for ax, img, name in zip(axes, fields, title):
                im = ax.imshow(img, cmap="jet")
                fig.colorbar(im, ax=ax, fraction=0.046)
                ax.set_title(name)
                ax.axis("off")
        fig.tight_layout()
        _save_figs(fig, self._path("DMD_reconstructed.png"), self.dpi, self.visualize)

    def fit(self):
        t0 = perf_counter()
        print(f"\nComputing DMD of {self.component} ... \n")
        self.compute()

        print(f"\n{self.r} DMD modes ({self.method} DMD), dt = {self.dt:g} s")
        print("\n   #   freq [Hz]  growth [1/s]   |lambda|     amplitude")

        for i in range(min(self.r, 10)):
            print(f"{i + 1:4d} {self.freq[i]:11.5g} {self.growth[i]:13.5g} "
                  f"{abs(self.lam[i]):10.6f} {self.amp[i]:13.5g}")
        tol = 1e-3 / (self.nt * self.dt)  # < 0.1 % amplitude change over the record = neutral
        n_grow = int(np.count_nonzero(self.growth > tol))
        n_decay = int(np.count_nonzero(self.growth < -tol))
        print(f"\n{n_grow} growing, {n_decay} decaying and {self.r - n_grow - n_decay} "
              f"neutral mode(s) (growth rate = Re(omega) > 0 means growing)\n")

        self.plot_modes()
        self.plot_dynamics()
        self.plot_spectra()
        self._show_reconstructed()

        if self.save_results:  # DMD reconstruction of every time point (and predicted ones)
            path = _write_reconstruction(self.phi, self.b, self.omega, self.t,
                                         self.out_dir / "DMD_reconstructed.npy",
                                         progress=self.progress)
            print(f"DMD reconstruction ({self.X.shape[0]} x {len(self.t)}) saved to {path.resolve()}")

        msg = f"\nCompleted in {(perf_counter() - t0) / 60:.1f} mins"
        if self.out_dir is not None:
            msg += (f" and results saved in {self.out_dir.resolve()}"
                    f"\nUse the `reconstruct` sub-command for a subset of modes, a frequency "
                    f"band, background/foreground parts or other prediction times.")
        print(msg)

    @staticmethod
    def reconstruct_from_files(dmd_dir, output=None, top=None, fmin=None, fmax=None,
                               part="all", omega_tol=1e-2, predict=0, chunk=32,
                               progress=True):
        """Rebuild the data X(t) = Re[ sum_j Phi_j b_j exp(omega_j t) ] from saved results.

        Args:
            dmd_dir: folder written by `save` (DMD_modes.npy, DMD_spectrum.npz, ...)
            output: output .npy path; default <dmd_dir>/DMD_reconstructed_<nt>modes.npy
            top: use only the `top` most energetic modes
            fmin, fmax: keep only modes with fmin <= |frequency| <= fmax [Hz]
            part: "all", "background" (|omega| < omega_tol, steady modes) or
                "foreground" (the remaining modes)
            omega_tol: threshold on |omega| [1/s] that defines the background modes
            predict: number of snapshots to add beyond the data
            chunk: number of snapshots rebuilt per block

        Complex-conjugate partners of the selected modes are always included.
        The result has shape [N, Nt + predict], like the input data.
        """
        d = Path(dmd_dir)
        for name in ("DMD_modes.npy", "DMD_spectrum.npz", "DMD_info.npz"):
            if not (d / name).is_file():
                raise FileNotFoundError(f"{name} not found in {d}")
        if chunk < 1:
            raise ValueError("chunk must be >= 1")
        if predict < 0:
            raise ValueError("predict must be >= 0")
        if top is not None and top < 1:
            raise ValueError("top must be >= 1")
        if part not in ("all", "background", "foreground"):
            raise ValueError("part must be 'all', 'background' or 'foreground'")
        if omega_tol <= 0:
            raise ValueError("omega_tol must be > 0")

        modes = np.load(d / "DMD_modes.npy", mmap_mode="r")

        with np.load(d / "DMD_spectrum.npz") as z:
            lam, omega, b, freq = z["lam"], z["omega"], z["b"], z["frequency"]

        with np.load(d / "DMD_info.npz") as z:
            dt, nt = float(z["dt"]), int(z["num_snapshots"])
        N, r = modes.shape

        sel = np.arange(r)
        if top is not None:
            sel = sel[:top]
        if fmin is not None:
            sel = sel[np.abs(freq[sel]) >= fmin]
        if fmax is not None:
            sel = sel[np.abs(freq[sel]) <= fmax]
        if part == "background":
            sel = sel[np.abs(omega[sel]) < omega_tol]
        elif part == "foreground":
            sel = sel[np.abs(omega[sel]) >= omega_tol]
        if len(sel) == 0:
            raise ValueError("No DMD mode matches the selection")
        sel = _with_conjugates(lam, sel)
        print(f"Using {len(sel)} of {r} DMD modes (|f| = "
              f"{np.abs(freq[sel]).min():.4g} to {np.abs(freq[sel]).max():.4g} Hz)")

        if output is None:
            tag = f"_{len(sel)}modes" + (f"_pred{predict}" if predict else "")
            output = d / f"DMD_reconstructed{tag}.npy"
        t = np.arange(nt + predict) * dt
        path = _write_reconstruction(np.ascontiguousarray(modes[:, sel]), b[sel], omega[sel],
                                     t, output, chunk, progress)
        print(f"Reconstruction ({N} x {len(t)}, [N, Nt]) saved to {path.resolve()}")
        return path


EXAMPLES = """examples:
  python dmd.py save -i piv_data.npz -c U -o ./results -t 0.002 -r 20
  python dmd.py save -i piv_data.mat -c W -o ./results -t 0.002 --order F --predict 100
  python dmd.py preview -i piv_data.npz -c V -t 0.002 -r 10 --dim 120 80
  python dmd.py reconstruct -p ./results/piv_data_20261128/U -r 4
  python dmd.py reconstruct -p ./results/piv_data_20261128/U --fmin 4.5 --fmax 5.5 --predict 50
  python dmd.py reconstruct -p ./results/piv_data_20261128/U --part background
"""


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog="dmd.py",
        description="Dynamic Mode Decomposition of Experimental data and Image data [N, Nt]: modes, "
                    "dynamics, spectra and growth/decay rates",
        epilog=EXAMPLES,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("-V", "--version", action="version", version=f"%(prog)s {__version__}")
    sub = parser.add_subparsers(dest="command", required=True,
                                metavar="{save,preview,reconstruct}")

    # options shared by every sub-command
    base = argparse.ArgumentParser(add_help=False)
    base.add_argument("--no-progress", action="store_true", help="Disable tqdm progress bars")

    # options shared by the analysis sub-commands
    analysis = argparse.ArgumentParser(add_help=False, parents=[base])
    g = analysis.add_argument_group("analysis options")
    g.add_argument("-i", "--input", required=True,
                   help="Input data file (.npz or .mat) with U, V, W, Vmag, each of shape "
                        "[N, Nt]: N = nx*ny flattened grid points in rows, Nt time instances "
                        "in columns")
    g.add_argument("-c", "--component", type=_component, default="U", metavar="{U,V,W,Vmag}",
                   help="Velocity component to analyse (default: U)")
    g.add_argument("-t", "--dt", type=float, required=True,
                   help="Time step between snapshots [s]")
    g.add_argument("-r", "--rank", type=int, default=50,
                   help="Truncation rank, r = min(U.shape[1], rank); also the number of DMD "
                        "modes computed, plotted and saved (default: 50)")
    g.add_argument("-m", "--method", choices=("exact", "projected"), default="exact",
                   help="exact: phi = X2 Vr Sr^-1 W (default); projected: phi = Ur W")
    g.add_argument("--predict", type=int, default=0,
                   help="Number of extra snapshots to predict beyond the data (default: 0)")
    g.add_argument("--dim", type=int, nargs=2, metavar=("NX", "NY"),
                   help="Grid size, to draw modes as 2D (nx, ny) images (default: `dim` from "
                        "the file; without it modes are drawn as 1D profiles)")
    g.add_argument("--order", type=_order, default="C", metavar="{C,F}",
                   help="Order in which each [nx, ny] field was flattened into a column of X: "
                        "C = row-major (NumPy, default), F = column-major (MATLAB)")

    p_save = sub.add_parser("save", parents=[analysis],
                            help="run the DMD and save all results to disk",
                            description="Run DMD and save arrays, CSV, figures and the DMD "
                                        "reconstruction.")
    p_save.add_argument("-o", "--output-dir", required=True,
                        help="Output directory; results go to "
                             "<output-dir>/<input-file-stem>_<YYYYMMDD>/<component>")
    p_save.add_argument("--dpi", type=int, default=300,
                        help="Resolution of saved figures (default: 300)")
    p_save.add_argument("--show", action="store_true",
                        help="Also display the figures while saving")

    sub.add_parser("preview", parents=[analysis],
                   help="run the DMD and only display figures (nothing saved)",
                   description="Run DMD and display figures. No files are written.")

    p_rc = sub.add_parser("reconstruct", parents=[base],
                          help="rebuild the data from saved DMD results",
                          description="Reconstruct X(t) = Re[sum phi b exp(omega t)] from the files "
                                      "written by `save`, optionally with a subset of modes "
                                      "and/or at future times. Output shape: [N, Nt].")
    p_rc.add_argument("-p", "--dmd-dir", required=True,
                      help="Folder written by `save` (contains DMD_modes.npy, ...)")
    p_rc.add_argument("-r", "--top", type=int,
                      help="Use only the K most energetic modes (default: all)")
    p_rc.add_argument("--fmin", type=float, help="Keep modes with |frequency| >= FMIN [Hz]")
    p_rc.add_argument("--fmax", type=float, help="Keep modes with |frequency| <= FMAX [Hz]")
    p_rc.add_argument("--part", choices=("all", "background", "foreground"), default="all",
                      help="background: steady modes with |omega| < --omega-tol; foreground: "
                           "all other modes (default: all)")
    p_rc.add_argument("-tol", "--omega-tol", type=float, default=1e-2,
                      help="|omega| threshold [1/s] for the background modes (default: 0.01)")
    p_rc.add_argument("--predict", type=int, default=0,
                      help="Number of extra snapshots to predict beyond the data (default: 0)")
    p_rc.add_argument("-o", "--output",
                      help="Output .npy filename (default: DMD_reconstructed_<nt>modes.npy in the "
                           "DMD folder)")
    p_rc.add_argument("--chunk", type=int, default=32,
                      help="Snapshots rebuilt per block (default: 32)")

    args = parser.parse_args(argv)
    progress = not args.no_progress

    try:
        if args.command == "reconstruct":
            DMD.reconstruct_from_files(
                args.dmd_dir,
                args.output,
                args.top,
                args.fmin,
                args.fmax,
                args.part,
                args.omega_tol,
                args.predict,
                chunk=args.chunk,
                progress=progress,
            )
            return

        save = args.command == "save"
        visualize = args.show if save else True
        if not visualize:
            plt.switch_backend("Agg")

        DMD(
            source=args.input,
            dt=args.dt,
            component=args.component,
            rank=args.rank,
            method=args.method,
            predict=args.predict,
            dim=tuple(args.dim) if args.dim else None,
            order=args.order,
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
