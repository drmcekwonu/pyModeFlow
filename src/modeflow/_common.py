"""Helpers shared by :mod:`pymodeflow.snap_pod` and :mod:`pymodeflow.spod`.

Data convention (both tools): every velocity component is an array of shape
``[N, Nt]`` with ``N = nx * ny`` flattened grid points in rows and ``Nt`` time
snapshots in columns, stored in a ``.npz`` or ``.mat`` file together with
``dim = [nx, ny]``.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from tqdm import tqdm

try:  # written by setuptools-scm at build time
    from ._version import __version__
except ImportError:  # running from a source tree that was never built / installed
    try:
        from importlib.metadata import version as _metadata_version

        __version__ = _metadata_version("pymodeflow")
    except Exception:  # pragma: no cover
        __version__ = "0+unknown"


COMPONENTS = ("U", "V", "W", "Vmag")
FONT = {"family": "serif", "fontsize": 13, "color": "navy"}


def chunks(total, size):
    """Return (start, stop) index pairs covering ``range(total)``."""
    return [(a, min(a + size, total)) for a in range(0, total, size)]


def bar(iterable, desc, unit="it", progress=True):
    """``tqdm`` progress bar that can be switched off."""
    return tqdm(iterable, desc=desc, unit=unit, disable=not progress)


def find_key(names, wanted):
    """Return the name in ``names`` matching ``wanted`` (exact first, then case-insensitive)."""
    if wanted in names:
        return wanted
    for n in names:
        if n.lower() == wanted.lower():
            return n
    return None


def missing_component(comp, names, filename):
    """Build a clear error for a velocity component that is not in the data file."""
    present = [n for n in names if n.lower() in {c.lower() for c in COMPONENTS}]
    msg = (f"Component '{comp}' is not in {filename}. "
           f"Components in the file: {present if present else list(names)}.")
    if comp == "W":
        msg += " (W is only present in 3-component data.)"
    return ValueError(msg)


def check_dim(dim):
    """Validate a grid size and return it as a tuple of two ints ``(nx, ny)``."""
    d = tuple(int(round(float(v))) for v in np.ravel(dim))
    if len(d) != 2 or min(d) < 1:
        raise ValueError(f"`dim` must be [nx, ny] with positive values, got {list(d)}")
    return d


def unflatten(rows, dim, order):
    """Fold flattened fields ``(k, N)`` back into ``k`` 2D fields ``(k, nx, ny)``.

    Every returned field ``fields[i]`` has shape ``(nx, ny)``.

    order="C": each field was flattened row-major (NumPy ``field.reshape(-1)``)
    order="F": each field was flattened column-major (MATLAB ``U(:)``)
    """
    nx, ny = dim
    rows = np.asarray(rows)
    k = rows.shape[0]
    if order == "C":
        return rows.reshape(k, nx, ny)
    if order == "F":
        return rows.reshape(k, ny, nx).transpose(0, 2, 1)
    raise ValueError("order must be 'C' or 'F'")


def save_figs(fig, path, dpi, visualize):
    """Save (optional), display (optional) and always close the figure."""
    if path is not None:
        fig.savefig(path, dpi=dpi, bbox_inches="tight")
    if visualize:
        plt.show(block=False)
        plt.pause(2)
    plt.close(fig)


def read_mat(path, comp):
    """Return ``(array, dim)`` from a .mat file (v5/v7 via SciPy, v7.3 via h5py)."""
    path = Path(path)
    try:
        from scipy.io import loadmat, whosmat

        names = [n for n, _, _ in whosmat(path)]
        ckey, dkey = find_key(names, comp), find_key(names, "dim")
        if ckey is None:
            raise missing_component(comp, names, path.name)
        want = [ckey] + ([dkey] if dkey else [])
        d = loadmat(path, variable_names=want, squeeze_me=True)
        return d[ckey], (d[dkey] if dkey else None)
    except NotImplementedError:  # MATLAB v7.3 files are HDF5
        try:
            import h5py
        except ImportError as exc:
            raise ValueError(f"{path.name} is a MATLAB v7.3 file; "
                             "install h5py (pip install 'pivmodes[mat73]') to read it") from exc
        with h5py.File(path, "r") as f:
            names = [k for k in f.keys() if not k.startswith("#")]
            ckey, dkey = find_key(names, comp), find_key(names, "dim")
            if ckey is None:
                raise missing_component(comp, names, path.name)
            arr = np.array(f[ckey]).T  # HDF5 stores MATLAB axes reversed
            dim = np.array(f[dkey]).T if dkey else None
        return arr, dim


def read_component(path, comp):
    """Read one velocity component (and ``dim`` if present) from a .npz or .mat file.

    Variable names are matched without regard to letter case. Returns
    ``(array, dim_or_None)``; the array is returned as stored.
    """
    path = Path(path)
    if path.suffix.lower() == ".npz":
        with np.load(path, allow_pickle=False) as d:
            keys = list(d.files)
            ckey, dkey = find_key(keys, comp), find_key(keys, "dim")
            if ckey is None:
                raise missing_component(comp, keys, path.name)
            return d[ckey], (d[dkey] if dkey else None)
    return read_mat(path, comp)


def component_type(text):
    """argparse type: case-insensitive component name -> canonical U, V, W or Vmag."""
    for c in COMPONENTS:
        if text.lower() == c.lower():
            return c
    raise argparse.ArgumentTypeError(f"choose from {', '.join(COMPONENTS)}")


def order_type(text):
    """argparse type: flatten order, ``C`` or ``F`` (case-insensitive)."""
    if text.upper() not in ("C", "F"):
        raise argparse.ArgumentTypeError("choose C or F")
    return text.upper()
