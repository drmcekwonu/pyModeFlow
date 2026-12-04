#!/usr/bin/python3

"""pymodeflow - modal decompositions of time-resolved experimental/image data

Two command line tools and Python classes share one data convention
(``[N, Nt]`` matrices, ``N = nx*ny``, stored in ``.npz``/``.mat`` files):

* :class:`~modeflow.snap_pod.SnapshotPOD` (``snap-pod``): snapshot POD by the method
  of snapshots - spatial modes, time coefficients, energy and PSD of the coefficients.
* :class:`~modeflow.spod.SpectralPOD` (``spod``): spectral POD with Welch's method
  (Schmidt & Colonius, AIAA J. 2020) - SPOD modes and the SPOD energy spectrum.

Please cite the software and the methods it implements, see ``CITATION.cff``.
"""

from ._common import __version__

__all__ = ["SnapshotPOD", "SpectralPOD", "SPOD", "DMD", "synthetic_piv", "__version__"]

# Submodules are imported lazily so that ``python -m modeflow.snap_pod`` starts cleanly
# and ``import modeflow`` stays fast.
_LAZY = {
    "SnapshotPOD": "snap_pod",
    "SpectralPOD": "spod",
    "DMD": "dmd",
    "SPOD": "spod",
    "synthetic_piv": "synthetic",
}


def __getattr__(name):
    if name in _LAZY:
        from importlib import import_module

        return getattr(import_module(f".{_LAZY[name]}", __name__), name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def main():
    """Print the available tools"""
    print(f"""pymodeflow {__version__}

  snap-pod   snapshotPOD         (also: python3 -m modeflow.snap_pod)
  spod       spectralPOD         (also: python3 -m modeflow.spod)
  dmd        DMD                 (also: python3 -m modeflow.dmd)

Run `snap-pod --help` or `spod --help`. Documentation: see README.md.""")
