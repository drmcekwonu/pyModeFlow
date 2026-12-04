import subprocess
import sys

import modeflow


def test_version_string():
    assert isinstance(modeflow.__version__, str) and modeflow.__version__


def test_public_api():
    for name in ("SnapshotPOD", "SpectralPOD", "SPOD", "DMD", "synthetic_piv"):
        assert hasattr(modeflow, name)


def test_modules_run_with_dash_m():
    for mod in ("modeflow.snap_pod", "modeflow.spod", "modeflow.dmd"):
        out = subprocess.run([sys.executable, "-m", mod, "--version"], capture_output=True, text=True)
        assert out.returncode == 0 and modeflow.__version__ in out.stdout
    out = subprocess.run([sys.executable, "-m", "modeflow"], capture_output=True, text=True)
    assert "snap-pod" in out.stdout and "spod" in out.stdout and "dmd" in out.stdout


def test_synthetic_generator_is_reproducible():
    a = modeflow.synthetic_piv(nx=6, ny=5, nt=64, seed=7)
    b = modeflow.synthetic_piv(nx=6, ny=5, nt=64, seed=7)
    assert a["U"].shape == (30, 64) and (a["U"] == b["U"]).all()
