import numpy as np
import pytest
from pymodeflow import SnapshotPOD
from pymodeflow.snap_pod import main


def run(src, **kw):
    kw.setdefault("progress", False)
    kw.setdefault("order", "C")
    m = SnapshotPOD(src, dt=0.01, **kw)
    m.compute()
    return m


def test_recovers_rank_and_energy(lowrank_npz):
    p, X, _ = lowrank_npz
    m = run(p, num_modes=3)
    assert m.r == 3                                   # rank-3 data: 3 modes carry 99 % of the energy
    assert m.energy_ratio[2] > 0.999999
    # singular values of the mean-removed data
    s_ref = np.linalg.svd(X - X.mean(axis=1, keepdims=True), compute_uv=False)[:3]
    np.testing.assert_allclose(m.s[:3], s_ref, rtol=1e-4)


def test_modes_are_orthonormal_and_span_the_signal(lowrank_npz):
    p, X, spatial = lowrank_npz
    m = run(p, num_modes=3)
    phi = m.modes.T                                   # (N, 3)
    np.testing.assert_allclose(phi.T @ phi, np.eye(3), atol=1e-4)
    # the 3 POD modes span the same subspace as the true spatial basis
    proj = phi @ (phi.T @ spatial)
    np.testing.assert_allclose(proj, spatial, atol=1e-4)


def test_time_coefficients_are_projection_of_fluctuations(lowrank_npz):
    p, X, _ = lowrank_npz
    m = run(p, num_modes=3)
    fluct = X - X.mean(axis=1, keepdims=True)
    np.testing.assert_allclose(np.abs(m.modes @ fluct), np.abs(m.coeffs), atol=1e-3)


def test_save_layout_and_rebuild_from_files(lowrank_npz, tmp_path):
    p, X, _ = lowrank_npz
    m = SnapshotPOD(p, dt=0.01, num_modes=2, order="C", target_dir=tmp_path / "res",
                    save_results=True, dpi=50, progress=False)
    m.fit()
    out = m.out_dir
    assert out.parent.name.startswith("lowrank_") and out.name == "U"   # <stem>_<date>/<component>
    # at least the optimal rank is stored even though only 2 modes were requested
    assert np.load(out / "POD_modes.npy").shape == (54, 3)
    for name in ("POD_coefficients.npy", "POD_mean.npy", "POD_info.npz", "eigs_result.csv",
                 "energy_ratio.png", "mode_1.png", "PSD.png", "psd_result_mode_1.csv"):
        assert (out / name).exists(), name
    with np.load(out / "POD_info.npz") as z:
        assert str(z["order"]) == "C" and float(z["dt"]) == 0.01 and int(z["optimal_rank"]) == 3
    rec = SnapshotPOD.reconstruct_from_files(out / "POD_modes.npy", progress=False)
    np.testing.assert_allclose(np.load(rec), X, rtol=1e-4, atol=1e-4)   # rank-3 data: exact


def test_reconstruct_with_fewer_modes_is_worse(lowrank_npz, tmp_path):
    p, X, _ = lowrank_npz
    m = SnapshotPOD(p, dt=0.01, order="C", target_dir=tmp_path, save_results=True, dpi=50, progress=False)
    m.fit()
    r1 = np.load(SnapshotPOD.reconstruct_from_files(m.out_dir / "POD_modes.npy", rank=1,
                                                    output=tmp_path / "r1", progress=False))
    r3 = np.load(SnapshotPOD.reconstruct_from_files(m.out_dir / "POD_modes.npy", rank=3,
                                                    output=tmp_path / "r3", progress=False))
    assert np.linalg.norm(r1 - X) > 10 * np.linalg.norm(r3 - X)


def test_psd_frequency_axis_uses_dt(lowrank_npz, tmp_path):
    p, *_ = lowrank_npz
    m = SnapshotPOD(p, dt=0.01, num_modes=1, order="C", target_dir=tmp_path, save_results=True,
                    dpi=50, progress=False)
    m.fit()
    freq = np.loadtxt(m.out_dir / "psd_result_mode_1.csv", delimiter=",", skiprows=1)[:, 1]
    assert freq[0] == 0 and freq[-1] == pytest.approx(0.5 / 0.01)      # Nyquist = 1/(2 dt)


def test_c_and_f_order_data_give_same_modes(npz_c, npz_f):
    a = run(npz_c, num_modes=2, order="C")
    b = run(npz_f, num_modes=2, order="F")
    np.testing.assert_allclose(a.s[:3], b.s[:3], rtol=1e-3)


def test_nan_values_are_tolerated(tmp_path, lowrank_npz):
    _, X, _ = lowrank_npz
    X = X.copy()
    X[3, 10] = np.nan
    p = tmp_path / "nan.npz"
    np.savez(p, U=X, dim=[9, 6])
    m = run(p, num_modes=2)
    assert np.isfinite(m.modes).all() and np.isfinite(m.s).all()


def test_dim_argument_overrides_and_is_required_without_file_dim(tmp_path, lowrank_npz):
    _, X, _ = lowrank_npz
    p = tmp_path / "nodim.npz"
    np.savez(p, U=X)
    with pytest.raises(ValueError, match="pass it with --dim"):
        run(p)
    assert run(p, dim=(9, 6)).dim == (9, 6)
    with pytest.raises(ValueError, match="Expected an array of shape"):
        run(p, dim=(7, 7))


@pytest.mark.parametrize("kw, msg", [
    (dict(dt=0), "dt must be > 0"),
    (dict(num_modes=0), "num_modes"),
    (dict(energy=1.5), "energy"),
    (dict(order="X"), "order"),
    (dict(component="Q"), "component"),
])
def test_invalid_arguments(lowrank_npz, kw, msg):
    p, *_ = lowrank_npz
    args = dict(dt=0.01)
    args.update(kw)
    with pytest.raises(ValueError, match=msg):
        SnapshotPOD(p, **args)


def test_missing_file_and_component(tmp_path, lowrank_npz):
    with pytest.raises(FileNotFoundError):
        SnapshotPOD(tmp_path / "nope.npz", dt=0.01)
    p, *_ = lowrank_npz
    with pytest.raises(ValueError, match="not in lowrank.npz"):
        SnapshotPOD(p, dt=0.01, component="W", progress=False).compute()


def test_cli_save_replot_reconstruct(lowrank_npz, tmp_path, capsys):
    p, X, _ = lowrank_npz
    main(["save", "-i", str(p), "-o", str(tmp_path / "out"), "-t", "0.01", "-m", "2",
          "--order", "C", "--dpi", "50", "--no-progress"])
    out = next((tmp_path / "out").glob("lowrank_*/U"))
    assert (out / "POD_modes.npy").exists()
    main(["replot", "-p", str(out / "POD_modes.npy"), "-m", "2", "-o", str(tmp_path / "fig"),
          "--dpi", "50", "--no-progress"])
    assert (tmp_path / "fig" / "mode_1.png").exists()
    main(["reconstruct", "-p", str(out / "POD_modes.npy"), "-o", str(tmp_path / "rec"),
          "--no-progress"])
    np.testing.assert_allclose(np.load(tmp_path / "rec.npy"), X, rtol=1e-4, atol=1e-4)


def test_cli_reports_errors_cleanly(lowrank_npz, tmp_path, capsys):
    p, *_ = lowrank_npz
    with pytest.raises(SystemExit) as e:
        main(["save", "-i", str(p), "-o", str(tmp_path / "o"), "-t", "0"])
    assert e.value.code == 1
    assert "dt must be > 0" in capsys.readouterr().err
    assert not (tmp_path / "o").exists()          # nothing is created on failure
