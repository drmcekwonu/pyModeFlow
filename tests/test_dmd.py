"""Tests for Dynamic Mode Decomposition (DMD)."""

from __future__ import annotations

import numpy as np
import pytest

from modeflow import DMD
from modeflow.dmd import _with_conjugates, main

DT = 0.01


@pytest.fixture()
def dmd_data(tmp_path):
    """A noise-free, rank-four system with two known conjugate eigenvalue pairs."""
    rng = np.random.default_rng(42)
    n_space, nt = 20, 120
    spatial = np.linalg.qr(rng.normal(size=(n_space, 4)))[0]
    time = np.arange(nt) * DT
    frequencies = (2.0, 5.0)
    growth_rates = (-0.3, 0.1)

    temporal = []
    for frequency, growth in zip(frequencies, growth_rates):
        envelope = np.exp(growth * time)
        phase = 2.0 * np.pi * frequency * time
        temporal.extend((envelope * np.cos(phase), envelope * np.sin(phase)))

    X = spatial @ np.asarray(temporal)
    path = tmp_path / "known_dynamics.npz"
    np.savez(path, U=X, dim=[4, 5])
    return path, X, frequencies, growth_rates


def test_recovers_known_eigenvalues_frequencies_and_growth(dmd_data):
    path, _, frequencies, growth_rates = dmd_data
    model = DMD(path, dt=DT, rank=4, progress=False)
    model.compute()

    assert model.r == 4
    assert model.lam.shape == (4,)
    assert model.phi.shape == (20, 4)
    assert model.dynamics.shape == (4, 120)

    # Each real oscillation produces a positive/negative frequency pair.
    recovered_freqs = np.sort(np.abs(model.freq))
    np.testing.assert_allclose(recovered_freqs, np.repeat(frequencies, 2), atol=1e-5)
    recovered_growth = np.sort(model.growth)
    np.testing.assert_allclose(recovered_growth, np.sort(np.repeat(growth_rates, 2)), atol=2e-4)

    expected_lam = []
    for frequency, growth in zip(frequencies, growth_rates):
        radius = np.exp(growth * DT)
        angle = 2.0 * np.pi * frequency * DT
        expected_lam.extend((radius * np.exp(1j * angle), radius * np.exp(-1j * angle)))
    for expected in expected_lam:
        assert np.min(np.abs(model.lam - expected)) < 2e-5


def test_exact_dmd_reconstructs_noise_free_data(dmd_data):
    path, X, *_ = dmd_data
    model = DMD(path, dt=DT, rank=4, method="exact", progress=False)
    model.compute()

    reconstructed = (model.phi @ model.dynamics).real
    np.testing.assert_allclose(reconstructed, X, rtol=2e-5, atol=2e-5)


def test_projected_dmd_recovers_same_eigenvalues(dmd_data):
    path, *_ = dmd_data
    exact = DMD(path, dt=DT, rank=4, method="exact", progress=False)
    projected = DMD(path, dt=DT, rank=4, method="projected", progress=False)
    exact.compute()
    projected.compute()

    np.testing.assert_allclose(np.sort_complex(exact.lam), np.sort_complex(projected.lam), atol=2e-5)
    assert projected.phi.shape == exact.phi.shape
    assert np.isfinite(projected.phi).all()


def test_modes_are_phase_normalized_and_amplitudes_sorted(dmd_data):
    path, *_ = dmd_data
    model = DMD(path, dt=DT, rank=4, progress=False)
    model.compute()

    pivots = model.phi[np.argmax(np.abs(model.phi), axis=0), np.arange(model.r)]
    np.testing.assert_allclose(pivots.imag, 0.0, atol=1e-10)
    assert np.all(pivots.real > 0)
    assert np.all(model.amp[:-1] >= model.amp[1:])
    np.testing.assert_allclose(model.amp, np.abs(model.b) * np.linalg.norm(model.phi, axis=0))


def test_rank_truncation_and_prediction_length(dmd_data):
    path, _, *_ = dmd_data
    model = DMD(path, dt=DT, rank=2, predict=7, progress=False)
    model.compute()

    assert model.r == 2
    assert model.t.shape == (127,)
    assert model.dynamics.shape == (2, 127)
    assert model.t[-1] == pytest.approx(126 * DT)
    assert np.isfinite(model.dynamics).all()


def test_projected_and_exact_modes_span_same_subspace(dmd_data):
    path, *_ = dmd_data
    exact = DMD(path, dt=DT, rank=4, method="exact", progress=False)
    projected = DMD(path, dt=DT, rank=4, method="projected", progress=False)
    exact.compute()
    projected.compute()

    q_exact = np.linalg.qr(exact.phi)[0]
    q_projected = np.linalg.qr(projected.phi)[0]
    np.testing.assert_allclose(q_exact @ q_exact.conj().T,
                               q_projected @ q_projected.conj().T, atol=2e-5)


def test_save_results_contains_expected_arrays_and_metadata(dmd_data, tmp_path):
    path, X, *_ = dmd_data
    model = DMD(path, dt=DT, rank=4, predict=3, target_dir=tmp_path / "results",
                save_results=True, dpi=50, progress=False)
    model.fit()
    out = model.out_dir

    for name in ("DMD_modes.npy", "DMD_dynamics.npy", "DMD_spectrum.npz", "DMD_info.npz",
                 "DMD_eigs.csv", "DMD_eigs.png", "DMD_omega.png", "DMD_spectrum.png",
                 "DMD_dynamics.png", "DMD_reconstructed.png", "DMD_reconstructed.npy"):
        assert (out / name).is_file(), name

    assert out.parent.name.startswith("known_dynamics_")
    assert out.name == "U"
    assert np.load(out / "DMD_modes.npy").shape == (20, 4)
    assert np.load(out / "DMD_dynamics.npy").shape == (4, 123)
    reconstructed = np.load(out / "DMD_reconstructed.npy")
    assert reconstructed.shape == (20, 123)
    np.testing.assert_allclose(reconstructed[:, :X.shape[1]], X, rtol=2e-5, atol=2e-5)

    with np.load(out / "DMD_info.npz") as info:
        assert tuple(info["dim"]) == (4, 5)
        assert str(info["order"]) == "C"
        assert float(info["dt"]) == pytest.approx(DT)
        assert int(info["rank"]) == 4
        assert int(info["num_snapshots"]) == X.shape[1]
        assert int(info["predict"]) == 3


def test_reconstruct_from_saved_files_matches_original_and_predicts(dmd_data, tmp_path):
    path, X, *_ = dmd_data
    model = DMD(path, dt=DT, rank=4, target_dir=tmp_path / "results",
                save_results=True, dpi=40, progress=False)
    model.fit()

    result_path = DMD.reconstruct_from_files(model.out_dir, output=tmp_path / "rebuilt",
                                              chunk=11, progress=False)
    rebuilt = np.load(result_path)
    assert rebuilt.shape == X.shape
    np.testing.assert_allclose(rebuilt, X, rtol=2e-5, atol=2e-5)

    predicted_path = DMD.reconstruct_from_files(model.out_dir, output=tmp_path / "predicted",
                                                 predict=5, chunk=8, progress=False)
    assert np.load(predicted_path).shape == (X.shape[0], X.shape[1] + 5)


def test_reconstruct_selection_and_conjugate_partners(dmd_data, tmp_path):
    path, X, *_ = dmd_data
    model = DMD(path, dt=DT, rank=4, target_dir=tmp_path / "results",
                save_results=True, dpi=40, progress=False)
    model.fit()

    # Selecting one member of an oscillatory pair must retain its conjugate.
    idx = int(np.argmin(np.abs(model.freq - 2.0)))
    selected = _with_conjugates(model.lam, [idx])
    assert len(selected) == 2
    assert np.min(np.abs(model.lam[selected] - np.conj(model.lam[idx]))) < 1e-8

    output = DMD.reconstruct_from_files(model.out_dir, output=tmp_path / "one_pair",
                                        fmin=1.9, fmax=2.1, progress=False)
    pair_reconstruction = np.load(output)
    assert pair_reconstruction.shape == X.shape
    assert np.isfinite(pair_reconstruction).all()
    assert np.linalg.norm(pair_reconstruction) > 0


def test_c_and_f_order_preserve_dmd_spectrum(dmd_data, tmp_path):
    path, X, *_ = dmd_data
    # Store the same physical [4, 5] field with F-order spatial flattening.
    fields = X.T.reshape(X.shape[1], 4, 5, order="C")
    X_f = np.stack([field.reshape(-1, order="F") for field in fields], axis=1)
    f_path = tmp_path / "known_dynamics_f.npz"
    np.savez(f_path, U=X_f, dim=[4, 5])

    c_model = DMD(path, dt=DT, rank=4, order="C", progress=False)
    f_model = DMD(f_path, dt=DT, rank=4, order="F", progress=False)
    c_model.compute()
    f_model.compute()

    np.testing.assert_allclose(np.sort_complex(c_model.lam), np.sort_complex(f_model.lam), atol=2e-5)
    np.testing.assert_allclose(np.sort(np.abs(c_model.freq)), np.sort(np.abs(f_model.freq)), atol=1e-5)


def test_invalid_constructor_arguments(dmd_data):
    path, *_ = dmd_data
    cases = [
        ({"component": "Q"}, "component"),
        ({"dt": 0}, "dt must be > 0"),
        ({"rank": 0}, "rank must be >= 1"),
        ({"method": "invalid"}, "method must be"),
        ({"predict": -1}, "predict must be >= 0"),
        ({"order": "X"}, "order must be"),
        ({"dpi": 0}, "dpi must be >= 1"),
        ({"save_results": True}, "target_dir is required"),
    ]
    for kwargs, message in cases:
        args = {"dt": DT}
        args.update(kwargs)
        with pytest.raises(ValueError, match=message):
            DMD(path, **args)


def test_missing_file_wrong_extension_and_missing_component(tmp_path, dmd_data):
    path, *_ = dmd_data
    with pytest.raises(FileNotFoundError, match="Input file not found"):
        DMD(tmp_path / "missing.npz", dt=DT)

    wrong = tmp_path / "data.csv"
    wrong.write_text("1,2,3\n")
    with pytest.raises(ValueError, match="Input must be a .npz or .mat"):
        DMD(wrong, dt=DT)

    with pytest.raises(ValueError, match=r"not in .*\.npz"):
        DMD(path, dt=DT, component="V", progress=False).compute()


def test_invalid_data_shape_and_too_few_snapshots(tmp_path):
    one_dimensional = tmp_path / "one_dimensional.npz"
    np.savez(one_dimensional, U=np.arange(10))
    with pytest.raises(ValueError, match="Expected a matrix"):
        DMD(one_dimensional, dt=DT, progress=False).compute()

    too_short = tmp_path / "too_short.npz"
    np.savez(too_short, U=np.ones((5, 2)))
    with pytest.raises(ValueError, match="At least 3 time instances"):
        DMD(too_short, dt=DT, progress=False).compute()


def test_zero_data_is_rejected(tmp_path):
    path = tmp_path / "zero.npz"
    np.savez(path, U=np.zeros((6, 10)), dim=[2, 3])
    with pytest.raises(ValueError, match="data is all zeros"):
        DMD(path, dt=DT, progress=False).compute()


def test_reconstruct_from_files_validates_options(dmd_data, tmp_path):
    path, *_ = dmd_data
    model = DMD(path, dt=DT, rank=4, target_dir=tmp_path / "results",
                save_results=True, dpi=40, progress=False)
    model.fit()

    invalid = [
        ({"chunk": 0}, "chunk must be >= 1"),
        ({"predict": -1}, "predict must be >= 0"),
        ({"top": 0}, "top must be >= 1"),
        ({"part": "invalid"}, "part must be"),
        ({"omega_tol": 0}, "omega_tol must be > 0"),
        ({"fmin": 1e6}, "No DMD mode matches"),
    ]
    for kwargs, message in invalid:
        with pytest.raises(ValueError, match=message):
            DMD.reconstruct_from_files(model.out_dir, progress=False, **kwargs)

    with pytest.raises(FileNotFoundError, match="DMD_modes.npy not found"):
        DMD.reconstruct_from_files(tmp_path / "missing", progress=False)


def test_cli_save_and_reconstruct(dmd_data, tmp_path):
    path, X, *_ = dmd_data
    main(["save", "-i", str(path), "-o", str(tmp_path / "cli_out"), "-t", str(DT),
          "-r", "4", "--predict", "2", "--dpi", "40", "--no-progress"])
    out = next((tmp_path / "cli_out").glob("known_dynamics_*/U"))

    for name in ("DMD_modes.npy", "DMD_dynamics.npy", "DMD_spectrum.npz", "DMD_info.npz",
                 "DMD_eigs.csv", "DMD_reconstructed.npy", "DMD_mode_1.png",
                 "DMD_dynamics.png", "DMD_eigs.png", "DMD_omega.png", "DMD_spectrum.png"):
        assert (out / name).is_file(), name

    main(["reconstruct", "-p", str(out), "-o", str(tmp_path / "cli_rebuilt"),
          "--chunk", "9", "--predict", "2", "--no-progress"])
    rebuilt = np.load(tmp_path / "cli_rebuilt.npy")
    assert rebuilt.shape == (X.shape[0], X.shape[1] + 2)
    np.testing.assert_allclose(rebuilt[:, :X.shape[1]], X, rtol=2e-5, atol=2e-5)


def test_cli_preview_and_error_reporting(dmd_data, tmp_path, capsys, monkeypatch):
    # Preview is exercised headlessly without GUI pauses during automated tests.
    monkeypatch.setattr("modeflow.dmd.plt.show", lambda *args, **kwargs: None)
    monkeypatch.setattr("modeflow.dmd.plt.pause", lambda *args, **kwargs: None)
    path, *_ = dmd_data
    main(["preview", "-i", str(path), "-t", str(DT), "-r", "4", "--no-progress"])

    with pytest.raises(SystemExit) as exc:
        main(["save", "-i", str(path), "-o", str(tmp_path / "bad"), "-t", "0"])
    assert exc.value.code == 1
    assert "dt must be > 0" in capsys.readouterr().err
    assert not (tmp_path / "bad").exists()
