"""Shared fixtures: small synthetic PIV-like data with a known answer."""

import os

os.environ.setdefault("MPLBACKEND", "Agg")  # headless, must be set before pyplot is imported

import numpy as np
import pytest

from modeflow.synthetic import synthetic_piv

NX, NY, NT, DT = 10, 8, 1500, 0.004  # fs = 250 Hz; nfft = 250 gives df = 1 Hz (5 and 12 Hz are bin-centred)


@pytest.fixture(scope="session")
def truth():
    """Ground-truth dict from synthetic_piv (C-order flattening)."""
    return synthetic_piv(nx=NX, ny=NY, nt=NT, dt=DT, order="C", seed=3)


@pytest.fixture(scope="session")
def truth_f():
    """The same field flattened in F (MATLAB) order."""
    return synthetic_piv(nx=NX, ny=NY, nt=NT, dt=DT, order="F", seed=3)


@pytest.fixture(scope="session")
def npz_c(tmp_path_factory, truth):
    p = tmp_path_factory.mktemp("data") / "piv_c.npz"
    np.savez(p, U=truth["U"], dim=truth["dim"])
    return p


@pytest.fixture(scope="session")
def npz_f(tmp_path_factory, truth_f):
    p = tmp_path_factory.mktemp("data") / "piv_f.npz"
    np.savez(p, u=truth_f["U"], dim=truth_f["dim"])  # lower-case key on purpose
    return p


@pytest.fixture(scope="session")
def mat_c(tmp_path_factory, truth):
    scipy_io = pytest.importorskip("scipy.io")
    p = tmp_path_factory.mktemp("data") / "piv_c.mat"
    scipy_io.savemat(p, {"U": truth["U"], "dim": np.array([truth["dim"]])})
    return p


@pytest.fixture()
def lowrank_npz(tmp_path):
    """Rank-3 data (plus a mean) on a 9 x 6 grid, [N, Nt] = [54, 80]."""
    rng = np.random.default_rng(0)
    N, nt, r = 9 * 6, 80, 3
    spatial = np.linalg.qr(rng.normal(size=(N, r)))[0]
    time = rng.normal(size=(r, nt)) * np.array([[5.0], [2.0], [1.0]])
    X = spatial @ time + 2.5
    p = tmp_path / "lowrank.npz"
    np.savez(p, U=X, dim=[9, 6])
    return p, X, spatial
