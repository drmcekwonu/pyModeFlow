"""Synthetic time-resolved PIV-like data for demos and tests.

The field is the sum of two travelling-wave structures (each oscillating at one
frequency and optionally growing/decaying), spatially smooth noise and a constant
mean. Because the truth is known, results of :mod:`pivmodes.snap_pod` and
:mod:`pivmodes.spod` can be checked against it.

    >>> from modeflow.synthetic import synthetic_piv
    >>> data = synthetic_piv(nx=12, ny=8, nt=256, dt=0.004)
    >>> data["U"].shape            # [N, Nt] with N = nx * ny
    (96, 256)
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter


def synthetic_piv(nx=60, ny=40, nt=5001, dt=0.002, tones=((5.0, 1.0), (12.0, 0.6)),
                  noise=3.0, mean=3.0, order="C", seed=1):
    """Return a dict with the synthetic component ``U`` and the ground truth.

    Parameters
    ----------
    nx, ny : grid size; ``nt`` snapshots ``dt`` seconds apart.
    tones : ``((frequency_Hz, amplitude), (frequency_Hz, amplitude))``.
    noise : standard deviation of the white noise before spatial smoothing.
    mean : constant added to every point (removed again by the POD tools).
    order : "C" or "F", the order in which every field is flattened into a column.

    Keys of the result: ``U`` ([N, Nt]), ``dim`` ([nx, ny]), ``dt``, ``order``,
    ``tones``, ``phi`` (list of the true complex spatial structures, each (nx, ny)),
    ``signal`` ((nx, ny, nt), without noise and mean).
    """
    if order not in ("C", "F"):
        raise ValueError("order must be 'C' or 'F'")
    rng = np.random.default_rng(seed)
    x = np.linspace(0, 1, nx)[:, None]
    y = np.linspace(0, 1, ny)[None, :]
    t = np.arange(nt) * dt
    phi1 = np.exp(2j * np.pi * 1.0 * x) * np.sin(np.pi * y)
    phi2 = np.exp(-2j * np.pi * 2.0 * x) * np.cos(np.pi * y) * np.ones_like(x)
    phis = (phi1, phi2)
    signal = np.zeros((nx, ny, nt))
    for (f, a), phi in zip(tones, phis):
        signal += a * np.real(phi[:, :, None] * np.exp(2j * np.pi * f * t))
    rough = gaussian_filter(rng.normal(size=(nx, ny, nt)), sigma=(2, 2, 0)) * noise
    field = signal + rough + mean
    return {
        "U": field.reshape(nx * ny, nt, order=order),
        "dim": np.array([nx, ny]),
        "dt": dt,
        "order": order,
        "tones": tuple(tones),
        "phi": [np.asarray(p) for p in phis],
        "signal": signal,
    }


def save_synthetic_npz(path, **kwargs):
    """Write :func:`synthetic_piv` data to an ``.npz`` file readable by the CLI tools."""
    data = synthetic_piv(**kwargs)
    path = Path(path)
    np.savez(path, U=data["U"], dim=data["dim"])
    return path


def main(argv=None):
    import argparse

    p = argparse.ArgumentParser(prog="python -m modeflow.synthetic",
                                description="Write a synthetic PIV-like .npz file.")
    p.add_argument("-o", "--output", type=str, help="output .npz file")
    p.add_argument("--nx", type=int, default=60)
    p.add_argument("--ny", type=int, default=40)
    p.add_argument("--nt", type=int, default=5001)
    p.add_argument("--dt", type=float, default=0.002)
    p.add_argument("--order", choices=("C", "F"), default="C")
    args = p.parse_args(argv)
    out = save_synthetic_npz(args.output, nx=args.nx, ny=args.ny, nt=args.nt, dt=args.dt, order=args.order)
    print(f"wrote {out} (U: [{args.nx * args.ny}, {args.nt}], dim = [{args.nx}, {args.ny}], dt = {args.dt} s)")


if __name__ == "__main__":
    main()
