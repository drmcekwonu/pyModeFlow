"""Snapshot Proper Orthogonal Decomposition (SnapshotPOD) of velocity-field from
experiments [PIV, PTV] and schlieren image data or other qualitative experiment data.

Uses the method of snapshots: the small nt x nt temporal correlation matrix is
diagonalized instead of running an SVD on the (grid points x nt) data matrix,
which is much faster and lighter on memory when grid points >> snapshots.

Input: a .npz or .mat file holding the velocity components U, V, W, Vmag and
`dim` = [nx, ny]. Every component is ALREADY FLATTENED: an array of shape
[nx*ny, nt] whose columns are the snapshots. The POD works directly on this
matrix; `dim` is only used to fold modes back to an nx-by-ny field for plots
(see --order). Pick the component to analyze with -c/--component.

Sub-commands
------------
save         run the analysis and WRITE results (arrays, CSVs, figures)
preview      run the analysis and only DISPLAY figures (nothing is written)
replot       re-draw modes from a previously saved POD_modes.npy
reconstruct  rebuild the data from saved POD_modes.npy + POD_coefficients.npy
"""

from __future__ import annotations

import argparse
from datetime import date
from pathlib import Path
from time import perf_counter

import matplotlib.pyplot as plt
import numpy as np
import scipy.signal as spy

from ._common import COMPONENTS, FONT, __version__, read_component
from ._common import bar as _bar
from ._common import check_dim as _check_dim
from ._common import chunks as _chunks
from ._common import component_type as _component
from ._common import order_type as _order
from ._common import save_figs as _save_figs
from ._common import unflatten as _unflatten

__all__ = ["SnapshotPOD"]


RANK_TOL = 1e-3
BLOCK = 1 << 16


def _mode_figure(mode, clim):
    if clim is None:  # symmetric auto-scaling around zero
        v = float(np.nanmax(np.abs(mode))) or 1.0
        vmin, vmax = -v, v
    else:
        vmin, vmax = clim
    fig, ax = plt.subplots()
    im = ax.imshow(mode, cmap="jet", vmin=vmin, vmax=vmax, interpolation="bicubic")
    fig.colorbar(im, ax=ax)
    ax.axis("off")
    fig.tight_layout()
    return fig


class SnapshotPOD:
    """Snapshot POD of one velocity component.

    Args:
        source (str): .npz or .mat file with U, V, W, Vmag ([nx*ny, nt], already
            flattened, one snapshot per column) and dim = [nx, ny]
        dt (float): Time step between snapshots [s]
        component (str): One of "U", "V", "W", "Vmag"
        num_modes (int): Number of modes to plot
        energy (float): Energy fraction that defines the optimal rank (0-1)
         dim (tuple): Grid size (nx, ny). Needed only when the data file has no `dim`;
            if both are given, this value is used
        order (str): How each [nx, ny] field was flattened, used only to fold
            modes back to 2D for plotting: "F" = column-major (MATLAB), "C" = row-major
        clim (tuple): (vmin, vmax) colour limits; None = auto per mode
        target_dir (str): Output root directory (required when save_results).
            results saved as <target_dir>_<YYYYMMDD>/<component>
        visualize (bool): Display figures interactively
        save_results (bool): Write arrays, CSVs and figures to disk. At least
            the optimal-rank number of modes/coefficients is saved so that the
            data can be rebuilt later with the `reconstruct` sub-command.
        dpi (int): Resolution of saved figures
        progress (bool): Show tqdm progress bars
    """

    def __init__(self,
                 source,
                 dt,
                 component="U",
                 num_modes=4,
                 energy=0.99,
                 dim=None,
                 order="C",
                 clim=None,
                 target_dir=None,
                 visualize=False,
                 save_results=False,
                 dpi=300,
                 progress=True):

        if num_modes < 1:
            raise ValueError("num_modes must be >= 1")
        if component not in COMPONENTS:
            raise ValueError(f"component must be one of {COMPONENTS}")
        if order not in ("F", "C"):
            raise ValueError("order must be 'F' or 'C'")
        if dt <= 0:
            raise ValueError("dt must be > 0")
        if not 0.0 < energy < 1.0:
            raise ValueError("energy must be between 0 and 1")
        if dpi < 1:
            raise ValueError("dpi must be >= 1")
        if clim is not None and not clim[0] < clim[1]:
            raise ValueError("clim must be (vmin, vmax) with vmin < vmax")

        self.source = Path(source)
        if not self.source.is_file():
            raise FileNotFoundError(f"Input file not found: {self.source}")
        if self.source.suffix.lower() not in (".npz", ".mat"):
            raise ValueError("Input must be a .npz or .mat file")

        self.component = component
        self.order = order
        self._dim_arg = self._check_dim(dim) if dim is not None else None
        self.dt = dt
        self.num_modes = num_modes
        self.energy_target = energy
        self.clim = tuple(clim) if clim is not None else None
        self.visualize = visualize
        self.save_results = save_results
        self.dpi = dpi
        self.progress = progress

        self.out_dir = None
        if save_results:
            if target_dir is None:
                raise ValueError("target_dir is required when saving results")
            self.out_dir = (Path(target_dir)
                            / f"{self.source.stem}_{date.today():%Y%m%d}/{component}")

        # filled by load_data() and compute()
        self.nt = self.dim = self.mean = self._X = None
        self.s = self.Vt = self.energy_ratio = None
        self.modes = self.coeffs = None
        self.r = self.m = None

    _check_dim = staticmethod(_check_dim)

    def _pbar(self, iterable, desc, unit="it"):
        return _bar(iterable, desc, unit, self.progress)

    def load_data(self):
        """Load the selected component as float32 snapshots of shape (nt, nx*ny).

        The file holds the flattened data as [nx*ny, nt]; it is transposed so that each row is one snapshot.
        Sets self.dim = (nx, ny).
        """
        print(f"Loading '{self.component}' from {self.source.name} ...")
        arr, dim = read_component(self.source, self.component)

        file_dim = self._check_dim(dim) if dim is not None else None
        if self._dim_arg is not None:
            dim = self._dim_arg  # explicit --dim wins over the file
            if file_dim is not None and file_dim != dim:
                print(f"Warning: --dim {list(dim)} overrides dim {list(file_dim)} stored in the file.")
        elif file_dim is not None:
            dim = file_dim
        else:
            raise ValueError(f"`dim` is not in {self.source.name}; pass it with --dim NX NY")

        arr = np.squeeze(np.asarray(arr))
        if arr.dtype.kind not in "fiu":
            raise ValueError(f"Velocity data must be numeric, got dtype {arr.dtype}")
        if arr.ndim != 2 or arr.shape[0] != dim[0] * dim[1]:
            raise ValueError(f"Expected an array of shape [nx*ny, nt] = [{dim[0] * dim[1]}, nt] "
                             f"for dim={list(dim)}, got {arr.shape}")
        if arr.shape[1] < 2:
            raise ValueError(f"Need at least 2 snapshots, found {arr.shape[1]}")

        self.dim = dim
        return np.ascontiguousarray(arr.T, dtype=np.float32)

    def compute(self):
        """Method of snapshots: eigen-decomposition of the nt x nt correlation matrix."""

        snaps = self.load_data()  # (nt, nx*ny)
        self.nt = snaps.shape[0]

        # use the NaN-aware mean and treat the fluctuation there as zero so the SVD stays finite.
        has_nan = bool(np.isnan(snaps).any())
        if has_nan:
            print("Warning: NaNs found in the data; they are set to zero after mean removal.")
            with np.errstate(all="ignore"):
                self.mean = np.nan_to_num(np.nanmean(snaps, axis=0))
        else:
            self.mean = snaps.mean(axis=0)
        snaps -= self.mean
        if has_nan:
            np.nan_to_num(snaps, copy=False)

        self._X = snaps
        n_grid = snaps.shape[1]
        blocks = _chunks(n_grid, BLOCK)

        # correlation matrix accumulated block-by-block in float64
        C = np.zeros((self.nt, self.nt), dtype=np.float64)
        for a, b in self._pbar(blocks, "Correlation matrix", "blk"):
            blk = self._X[:, a:b]
            C += blk @ blk.T

        print("Solving Eigen Decomposition ...")
        lam, V = np.linalg.eigh(C)
        lam = np.clip(lam[::-1], 0.0, None)
        V = V[:, ::-1]
        s = np.sqrt(lam)

        k = int(np.count_nonzero(s > RANK_TOL * s[0]))
        if k == 0:
            raise ValueError("All snapshots are identical; nothing to decompose")
        lam, self.s, self.Vt = lam[:k], s[:k], V[:, :k].T
        self.energy_ratio = np.cumsum(lam) / lam.sum()

        # smallest rank whose cumulative energy reaches the target
        self.r = min(int(np.searchsorted(self.energy_ratio, self.energy_target)) + 1, k)
        self.m = min(self.num_modes, k)

        # when saving, keep at least the optimal rank so the data can be rebuilt
        keep = max(self.m, self.r) if self.save_results else self.m
        self.coeffs = self.s[:keep, None] * self.Vt[:keep]  # (keep, nt)

        Vk = self.Vt[:keep].astype(np.float32)
        sk = self.s[:keep, None].astype(np.float32)
        self.modes = np.empty((keep, n_grid), dtype=np.float32)  # flattened, (keep, nx*ny)
        for a, b in self._pbar(blocks, "Computing modes", "blk"):
            self.modes[:, a:b] = (Vk @ self._X[:, a:b]) / sk

        if self.save_results:
            self.out_dir.mkdir(parents=True, exist_ok=True)
            np.save(self.out_dir/"POD_modes.npy", np.ascontiguousarray(self.modes.T))  # (nx*ny, keep)
            np.save(self.out_dir/"POD_coefficients.npy", self.coeffs)                 # (keep, nt)
            np.save(self.out_dir/"POD_mean.npy", self.mean)                           # (nx*ny,)
            np.savez(self.out_dir/"POD_info.npz", dim=np.array(self.dim), order=self.order,
                     component=self.component, dt=self.dt, optimal_rank=self.r, num_snapshots=self.nt)

    def _path(self, name):
        return None if self.out_dir is None else self.out_dir/name

    def plot_energy(self):
        """Cumulative energy ratio, normalized singular values and the CSV."""
        k = len(self.s)
        x = np.arange(1, k + 1)

        fig, ax = plt.subplots()
        ax.plot(x, self.energy_ratio, "g.-")
        ax.axvline(self.r, color="gray", linestyle="--")
        ax.set_xlim(left=1)
        ax.set_xlabel("Truncated SVD size, $r$", fontdict=FONT)
        ax.set_ylabel(r"Energy ratio $\epsilon(r)$", fontdict=FONT)
        ax.text(0.95, 0.1, f"Optimal SnapshotPOD rank = {self.r}", transform=ax.transAxes, ha="right", fontdict=FONT)
        fig.tight_layout()
        _save_figs(fig, self._path("energy_ratio.png"), self.dpi, self.visualize)

        e_norm = 100.0 * self.s / self.s.sum()
        fig, ax = plt.subplots()
        ax.semilogy(x, e_norm, "r.-")
        ax.set_xlim(left=1)
        ax.set_xlabel("SnapshotPOD modes", fontdict=FONT)
        ax.set_ylabel(r"% TKE", fontdict=FONT)
        fig.tight_layout()
        _save_figs(fig, self._path("POD_energies.png"), self.dpi, self.visualize)

        if self.save_results:
            table = np.column_stack([x, e_norm, self.energy_ratio])
            np.savetxt(self.out_dir / "mode_energies.csv", table, delimiter=",",
                       header="modes,s_norm (%),energy_ratio", comments="")

    def plot_modes(self):
        fields = _unflatten(self.modes[: self.m], self.dim, self.order)
        for i in self._pbar(range(self.m), "Plotting modes", "mode"):
            fig = _mode_figure(fields[i], self.clim)
            _save_figs(fig, self._path(f"mode_{i + 1}.png"), self.dpi, self.visualize)

    def plot_coefficients(self):
        t = np.arange(self.nt) * self.dt
        fig, axes = plt.subplots(self.m, 1, figsize=(10, max(3, 2 * self.m)),
                                 sharey=True, squeeze=False)
        for i, ax in enumerate(axes[:, 0]):
            ax.plot(t, self.coeffs[i], color=plt.cm.tab10(i % 10))
            ax.set_title(f"Mode {i + 1}")
            ax.set_xlim(left=0)
        fig.supylabel("SnapshotPOD Coefficients", **FONT)
        fig.supxlabel("Time [s]", **FONT)
        fig.tight_layout()
        _save_figs(fig, self._path("POD_coefficients.png"), self.dpi, self.visualize)

    def plot_psd(self):
        """Welch PSD of the plotted coefficients in one call; one figure save."""
        freq, Pxx = spy.welch(self.coeffs[: self.m], fs=1.0 / self.dt, window="hann",
                              scaling="spectrum", nperseg=min(256, self.nt), axis=-1)
        fig, axes = plt.subplots(self.m, 1, figsize=(10, max(3, 2 * self.m)), sharey=True, squeeze=False)
        for i, ax in enumerate(axes[:, 0]):
            ax.semilogy(freq, Pxx[i], color=plt.cm.tab10(i % 10))
            ax.set_title(f"Mode {i + 1}")
            ax.set_xlim(left=0)
            if self.save_results:
                np.savetxt(self.out_dir / f"psd_result_mode_{i + 1}.csv",
                           np.column_stack([Pxx[i], freq]), delimiter=",",
                           header="PSD,freq", comments="")
        fig.supylabel("PSD", **FONT)
        fig.supxlabel("Frequency [Hz]", **FONT)
        fig.tight_layout()
        _save_figs(fig, self._path("PSD.png"), self.dpi, self.visualize)

    def reconstructed_data(self):
        """Display snapshot 1 next to its rank-r reconstruction (visual check only)."""
        Vr = self.Vt[: self.r].astype(np.float32)

        recon = Vr[:, 0] @ (Vr @ self._X) + self.mean
        orig = self._X[0] + self.mean
        pair = _unflatten(np.stack([orig, recon]), self.dim, self.order)
        fig, axes = plt.subplots(1, 2, figsize=(10, 5))
        for ax, img, title in zip(axes, pair, (f"Raw {self.component}", f"{self.r}-mode reconstructed")):
            im = ax.imshow(img, cmap="jet")
            fig.colorbar(im, ax=ax, fraction=0.04)
            ax.set_title(title)
            ax.axis("off")
        fig.tight_layout()
        _save_figs(fig, self._path("reconstructed_snapshot.png"), self.dpi, self.visualize)

    def fit(self):
        t0 = perf_counter()
        print(f"\nComputing SnapshotPOD of {self.source} ({self.component}) ... It takes some time!\n")
        self.compute()

        print(f"Loaded {self.nt} snapshots of {self.dim[0] * self.dim[1]} points "
              f"(nx={self.dim[0]}, ny={self.dim[1]}); "
              f"optimal rank for {self.energy_target:.0%} energy: {self.r}")
        self.plot_modes()
        self.plot_coefficients()
        self.plot_energy()
        self.plot_psd()
        self.reconstructed_data()      # run for save, preview and --show alike

        msg = f"\nCompleted in {(perf_counter() - t0) / 60:.1f} mins"

        if self.out_dir is not None:
            msg += (f" and results saved in {self.out_dir.resolve()}"
                    f"\n{len(self.coeffs)} modes saved (optimal rank = {self.r}). "
                    f"\nRebuild the data with the `reconstruct` sub-command.")
        print(msg)

    @staticmethod
    def plot_all_modes(path, output_dir=None, num_modes=None, clim=None,
                       visualize=False, dpi=300, progress=True, dim=None, order=None):
        """Plot modes from a saved POD_modes.npy, shape (nx*ny, K).

        dim and order are read from POD_info.npz next to the modes file unless
        given explicitly.
        """
        path = Path(path)
        if not path.is_file():
            raise FileNotFoundError(f"File not found: {path}")

        modes = np.load(path, mmap_mode="r")
        if modes.ndim != 2:
            raise ValueError(f"Expected a (nx*ny, K) array, got shape {modes.shape}")

        info = path.with_name("POD_info.npz")
        if (dim is None or order is None) and info.is_file():
            with np.load(info) as d:
                if dim is None:
                    dim = tuple(int(v) for v in d["dim"])
                if order is None:
                    order = str(d["order"])
        if dim is None:
            raise ValueError("Grid size unknown: POD_info.npz not found next to the modes; pass --dim NX NY")

        order = order or "C"
        if dim[0] * dim[1] != modes.shape[0]:
            raise ValueError(f"dim {tuple(dim)} does not match {modes.shape[0]} grid points")

        if output_dir is not None:
            Path(output_dir).mkdir(parents=True, exist_ok=True)

        k = modes.shape[1] if num_modes is None else min(num_modes, modes.shape[1])
        for n in _bar(range(k), "Plotting modes", "mode", progress):
            field = _unflatten(np.asarray(modes[:, n])[None, :], dim, order)[0]
            fig = _mode_figure(field, clim)
            out = None if output_dir is None else Path(output_dir)/f"mode_{n + 1}.png"
            _save_figs(fig, out, dpi, visualize)

    @staticmethod
    def reconstruct_from_files(modes_path, coeff_path=None, output=None, mean_path=None,
                               use_mean=True, rank=None, chunk=32, progress=True):
        """Rebuild the data from saved POD files:  X ~ mean + modes @ coefficients.

        Everything stays flattened, so the result has the same layout as the
        input file: [nx*ny, nt], one snapshot per column.

        Args:
            modes_path: POD_modes.npy, shape (nx*ny, K)
            coeff_path: POD_coefficients.npy, shape (K, nt); default is the file
                next to modes_path
            output: output .npy path; default <modes dir>/reconstructed_rank<k>.npy
            mean_path: POD_mean.npy, shape (nx*ny,); default is the file next to
                modes_path, if it exists
            use_mean: add the mean back
            rank: number of modes to use (default: all saved modes)
            chunk: number of snapshots rebuilt per block
            progress: Display progress bar for the reconstruction.

        The result is written block-by-block to disk, so it never has to fit
        in memory.
        """
        modes_path = Path(modes_path)
        coeff_path = Path(coeff_path) if coeff_path else modes_path.with_name("POD_coefficients.npy")
        for p in (modes_path, coeff_path):
            if not p.is_file():
                raise FileNotFoundError(f"File not found: {p}")

        modes = np.load(modes_path, mmap_mode="r")
        coeffs = np.load(coeff_path, mmap_mode="r")
        if modes.ndim != 2 or coeffs.ndim != 2:
            raise ValueError(f"Expected modes (nx*ny, K) and coefficients (K, nt); "
                             f"got {modes.shape} and {coeffs.shape}")
        P, K = modes.shape
        if coeffs.shape[0] != K:
            raise ValueError(f"Mode count mismatch: {K} modes vs {coeffs.shape[0]} coefficient rows")
        N = coeffs.shape[1]

        k = K if rank is None else rank
        if k < 1:
            raise ValueError("rank must be >= 1")
        if k > K:
            print(f"Only {K} modes were saved; using rank {K} instead of {k}.")
            k = K

        M = np.ascontiguousarray(modes[:, :k], dtype=np.float32)
        Cf = np.ascontiguousarray(coeffs[:k], dtype=np.float32)

        mean = None
        if use_mean:
            mp = Path(mean_path) if mean_path else modes_path.with_name("POD_mean.npy")
            if mp.is_file():
                mean = np.load(mp).astype(np.float32).reshape(-1, 1)
                if mean.shape[0] != P:
                    raise ValueError(f"Mean has {mean.shape[0]} points, modes have {P}")
            elif mean_path:
                raise FileNotFoundError(f"File not found: {mp}")
            else:
                print("No POD_mean.npy found next to the modes; reconstructing without the mean.")

        out_path = Path(output) if output else modes_path.with_name(f"reconstructed_rank{k}.npy")
        if out_path.suffix != ".npy":
            out_path = out_path.with_name(out_path.name + ".npy")
        out_path.parent.mkdir(parents=True, exist_ok=True)

        out = np.lib.format.open_memmap(out_path, mode="w+", dtype=np.float32, shape=(P, N))
        for a, b in _bar(_chunks(N, chunk), "Reconstructing", "blk", progress):
            block = M @ Cf[:, a:b]  # (nx*ny, snapshots in block)
            if mean is not None:
                block += mean
            out[:, a:b] = block
        out.flush()
        del out
        print(f"Rank-{k} reconstructed with dimension ({P} x {N}, [nx*ny, nt]) saved to {out_path.resolve()}")
        return out_path


def _energy(text):
    v = float(text)
    if not 0.0 < v < 1.0:
        raise argparse.ArgumentTypeError("must be between 0 and 1")
    return v


EXAMPLES = """examples:
  python3 snap_pod.py save -i piv_data.npz -c U -o ./results -t 0.002 -m 6
  python3 snap_pod.py save -i piv_data.npz -c U -o ./results -t 0.002 -m 6 --show    # display plots while saving
  python3 snap_pod.py save -i piv_data.npz -c V -o ./results -t 0.002 --order C
  python3 snap_pod.py save -i piv_data.npz -c W -o ./results -t 0.002 --dim 120 80   # file without dim
  python3 snap_pod.py preview -i piv_data.npz -c V -t 0.002
  python3 snap_pod.py replot -p ./results/piv_data_20261202/U/POD_modes.npy -m 4 -o ./figures
  python3 snap_pod.py reconstruct -p ./results/piv_data_20261202/U/POD_modes.npy -r 10
"""


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog="snap_pod.py",
        description="Snapshot Proper Orthogonal Decomposition (method of snapshots) of velocity field",
        epilog=EXAMPLES,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("-V", "--version", action="version", version=f"%(prog)s {__version__}")
    sub = parser.add_subparsers(dest="command", required=True, metavar="{save,preview,replot,reconstruct}")

    # options shared by every sub-command
    base = argparse.ArgumentParser(add_help=False)
    base.add_argument("--no-progress", action="store_true", help="Disable tqdm progress bars")

    # options shared by the analysis sub-commands
    analysis = argparse.ArgumentParser(add_help=False, parents=[base])
    g = analysis.add_argument_group("analysis options")
    g.add_argument("-i", "--input", "--input-dir", dest="input", required=True,
                   help="Input data file (.npz or .mat) with flattened U, V, W, Vmag "
                        "[nx*ny, nt] and dim [nx, ny]")
    g.add_argument("-c", "--component", type=_component, default="U", metavar="{U,V,W,Vmag}",
                   help="Velocity component or magnitude to analyse (default: U)")
    g.add_argument("-t", "--dt", type=float, required=True, help="Time step between snapshots [s]")
    g.add_argument("-m", "--num-modes", type=int, default=4, help="Number of modes to plot (default: 4)")
    g.add_argument("-e", "--energy", type=_energy, default=0.99,
                   help="Energy fraction defining the optimal rank (default: 0.99)")
    g.add_argument("-d", "--dim", type=int, nargs=2, metavar=("NX", "NY"),
                   help="Grid size; needed only if the data file has no `dim` "
                        "(overrides the file's dim if both exist)")
    g.add_argument("-ord", "--order", type=_order, default="C", metavar="{C,F}",
                   help="How each [nx, ny] field was flattened; only affects how modes are "
                        "folded back for plotting, not the POD. F = column-major (MATLAB U(:), "
                        "default), C = row-major (NumPy flatten)")
    g.add_argument("-cb", "--cbar-limit", type=float, nargs=2, metavar=("VMIN", "VMAX"),
                   help="Colour-bar limits for modes (default: auto, symmetric per mode)")

    p_save = sub.add_parser("save", parents=[analysis],
                            help="run the analysis and save all results to disk",
                            description="Run SnapshotPOD and save arrays, CSV files and figures.")
    p_save.add_argument("-o", "--output-dir", required=True,
                        help="Output directory; the date is appended to its name and results "
                             "go to <output-dir>_<date>/<component>  "
                             "(e.g. ./run01 -> ./run01_YYYYMMDD/U)")
    p_save.add_argument("--dpi", type=int, default=300, help="Resolution of saved figures (default: 300)")
    p_save.add_argument("--show", action="store_true", help="Also display the figures while saving")

    sub.add_parser("preview", parents=[analysis],
                   help="run the analysis and only display figures (nothing saved)",
                   description="Run SnapshotPOD and display figures. No files are written.")

    p_replot = sub.add_parser("replot", parents=[base],
                              help="re-plot modes from a saved POD_modes.npy",
                              description="Plot modes from a saved POD_modes.npy (nx*ny, K). The grid "
                                      "size and flatten order are read from POD_info.npz next to it.")
    p_replot.add_argument("-p", "--path", required=True, help="Path to POD_modes.npy")
    p_replot.add_argument("-m", "--num-modes", type=int, help="Number of modes to plot")
    p_replot.add_argument("-d", "--dim", type=int, nargs=2, metavar=("NX", "NY"),
                          help="Grid size (default: read from POD_info.npz)")
    p_replot.add_argument("-ord", "--order", type=_order, default="C", metavar="{C, F}",
                          help="Flatten order (default: read from POD_info.npz)")
    p_replot.add_argument("-cb", "--cbar-limit", type=float, nargs=2, metavar=("VMIN", "VMAX"),
                          help="Colour-bar limits (default: auto)")
    p_replot.add_argument("-o", "--output-dir", help="Save figures here (otherwise display only)")
    p_replot.add_argument("--dpi", type=int, default=300)
    p_replot.add_argument("--show", action="store_true", help="Display figures even when saving")

    p_rc = sub.add_parser("reconstruct", parents=[base],
                          help="rebuild the data from saved modes and coefficients",
                          description="Reconstruct X = mean + modes @ coefficients from the .npy "
                                      "files written by `save`. The output has the same layout as "
                                      "the input data: [nx*ny, nt].")
    p_rc.add_argument("-p", "--modes-path", required=True, help="Path to POD_modes.npy")
    p_rc.add_argument("-c", "--coeffs-path",
                      help="Path to POD_coefficients.npy (default: next to the modes file)")
    p_rc.add_argument("-mu", "--mean-path", help="Path to POD_mean.npy (default: next to the modes file)")
    p_rc.add_argument("--no-mean", action="store_true", help="Do not add the mean back")
    p_rc.add_argument("-r", "--rank", type=int, help="Number of modes to use (default: all saved modes)")
    p_rc.add_argument("-o", "--output", help="Output .npy file (default: reconstructed_rank<k>.npy "
                                             "next to the modes file)")
    p_rc.add_argument("-ch", "--chunk", type=int, default=32, help="Snapshots rebuilt per block (default: 32)")

    args = parser.parse_args(argv)
    progress = not args.no_progress

    try:
        if args.command == "reconstruct":
            SnapshotPOD.reconstruct_from_files(
                args.modes_path,
                args.coeffs_path,
                args.output,
                args.mean_path,
                use_mean=not args.no_mean,
                rank=args.rank,
                chunk=args.chunk,
                progress=progress,
            )
            return

        clim = tuple(args.cbar_limit) if args.cbar_limit else None
        if args.command == "replot":
            visualize = args.show or args.output_dir is None
        elif args.command == "save":
            visualize = args.show
        else:  # preview
            visualize = True
        if not visualize:
            plt.switch_backend("Agg")

        if args.command == "replot":
            SnapshotPOD.plot_all_modes(
                args.path,
                args.output_dir,
                args.num_modes,
                clim,
                visualize,
                args.dpi,
                progress,
                dim=tuple(args.dim) if args.dim else None, order=args.order
            )
        else:
            save = args.command == "save"
            SnapshotPOD(
                source=args.input,
                dt=args.dt,
                component=args.component,
                num_modes=args.num_modes,
                energy=args.energy,
                order=args.order,
                dim=tuple(args.dim) if args.dim else None,
                clim=clim,
                target_dir=args.output_dir if save else None,
                visualize=visualize,
                save_results=save,
                dpi=args.dpi if save else 300,
                progress=progress
            ).fit()
    except (FileNotFoundError, ValueError, OSError) as exc:
        parser.exit(1, f"error: {exc}\n")


if __name__ == "__main__":
    main()
