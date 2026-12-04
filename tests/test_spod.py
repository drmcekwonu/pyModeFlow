import numpy as np
import pytest
import scipy.signal as ss
from pymodeflow import SPOD, SpectralPOD
from pymodeflow.spod import _auto_nfft, _make_window, _select_peaks, main

from tests.conftest import DT, NT

NFFT = 250


def run(src, **kw):
    kw.setdefault("progress", False)
    kw.setdefault("nfft", NFFT)
    kw.setdefault("order", "C")
    m = SpectralPOD(src, dt=DT, **kw)
    m.compute()
    return m


@pytest.fixture(scope="module")
def spod_c(npz_c):
    return run(npz_c, num_modes=3, ddof=0)


def test_alias_and_block_count(spod_c):
    assert SPOD is SpectralPOD
    # Eq. (28): N_blk = floor((Nt - N_ovlp) / (N_FFT - N_ovlp))
    assert spod_c.nblk == (NT - NFFT // 2) // (NFFT - NFFT // 2) == 11
    assert spod_c.freq[1] == pytest.approx(1 / (NFFT * DT))       # df = fs / N_FFT
    assert spod_c.freq[-1] == pytest.approx(0.5 / DT)             # f_max = fs / 2


def test_auto_nfft_rule():
    assert _auto_nfft(9000) == 512      # the paper's VAWT example uses N_FFT = 512, N_blk = 34
    assert (9000 - 256) // (512 - 256) == 34
    assert _auto_nfft(100) == 8


def test_hamming_window_and_correction():
    w, a_amp, a_energy = _make_window("hamming", 64)
    j = np.arange(64)
    np.testing.assert_allclose(w, 0.54 - 0.46 * np.cos(2 * np.pi * j / 63))   # Eq. (29)
    assert a_amp == pytest.approx(64 / w.sum())                                # Eq. (30)
    assert a_energy == pytest.approx(np.sqrt(64 / (w ** 2).sum()))


def test_total_energy_matches_scipy_welch(npz_c, truth, spod_c):
    """The sum of all SPOD eigenvalues is the PSD: compare with an independent Welch estimate."""
    Q = truth["U"] - truth["U"].mean(axis=1, keepdims=True)
    _, P = ss.welch(Q, fs=1 / DT, window=spod_c.window, nperseg=NFFT, noverlap=NFFT // 2,
                    detrend=False, scaling="spectrum", axis=1)
    np.testing.assert_allclose(spod_c.lam.sum(axis=1), P.sum(axis=0), rtol=1e-4)


def test_snapshot_method_equals_full_csd_eigendecomposition(truth, spod_c):
    Q = (truth["U"] - truth["U"].mean(axis=1, keepdims=True)).T
    step, nb = NFFT - NFFT // 2, spod_c.nblk
    w = spod_c.window
    Qh = np.stack([np.fft.rfft(Q[k * step:k * step + NFFT] * w[:, None], axis=0) * (spod_c.a_w / NFFT)
                   for k in range(nb)], axis=2)                          # (nf, N, N_blk)
    for j in (5, 12, 40):
        C = Qh[j] @ Qh[j].conj().T / nb * (2 if 0 < j < NFFT // 2 else 1)   # explicit N x N CSD, ddof = 0
        ev, V = np.linalg.eigh(C)
        ev, V = ev[::-1], V[:, ::-1]
        np.testing.assert_allclose(spod_c.lam[j, :3], ev[:3], rtol=1e-3, atol=1e-6 * ev[0])
        for i in range(2):
            assert abs(np.vdot(V[:, i], spod_c.modes[j][:, i])) > 0.999


def test_modes_are_orthonormal_in_weighted_inner_product(spod_c):
    Phi = spod_c.modes[5]
    G = Phi.conj().T @ (spod_c.weights[:, None] * Phi)
    np.testing.assert_allclose(G, np.eye(3), atol=1e-4)


def test_tonal_peaks_and_energy(spod_c, truth):
    f = spod_c.freq
    lam1 = spod_c.lam[:, 0]
    peaks = sorted(f[_select_peaks(f, lam1)])
    assert peaks[:2] == pytest.approx([5.0, 12.0])
    for (freq, amp), phi in zip(truth["tones"], truth["phi"]):
        j = int(np.argmin(abs(f - freq)))
        expected = amp ** 2 / 2 * np.sum(np.abs(phi) ** 2)               # A^2/2 per point, summed over the grid
        assert spod_c.lam[j, 0] == pytest.approx(expected, rel=0.1)
        assert spod_c.lam[j, 0] / spod_c.lam[j].sum() > 0.9              # low-rank: one dominant mode


def test_leading_modes_recover_the_true_spatial_structures(spod_c, truth):
    for (freq, _), phi in zip(truth["tones"], truth["phi"]):
        j = int(np.argmin(abs(spod_c.freq - freq)))
        mode, ref = spod_c.modes[j][:, 0], phi.reshape(-1)
        cos = abs(np.vdot(mode, ref)) / np.linalg.norm(mode) / np.linalg.norm(ref)
        assert cos > 0.99


def test_confidence_bounds_follow_eq_31(spod_c):
    from scipy.stats import chi2
    lam, lo, hi = spod_c.lam, spod_c.lam_lo, spod_c.lam_hi
    assert np.all(lo <= lam + 1e-30) and np.all(hi >= lam)
    dof = 2 * spod_c.nblk
    np.testing.assert_allclose(lo[7, 0], dof * lam[7, 0] / chi2.ppf(0.995, dof))
    np.testing.assert_allclose(hi[7, 0], dof * lam[7, 0] / chi2.ppf(0.005, dof))


def test_ddof_changes_eigenvalues_by_bessel_factor(npz_c, spod_c):
    paper = run(npz_c, num_modes=3, ddof=1)
    nb = spod_c.nblk
    np.testing.assert_allclose(paper.lam[5:20], spod_c.lam[5:20] * nb / (nb - 1), rtol=1e-3)


def test_energy_correction_gives_parseval_balance(npz_c):
    m = run(npz_c, correction="energy", ddof=0)
    assert m.parseval == pytest.approx(1.0, abs=0.15)


def test_f_order_data_gives_same_spectrum_and_modes(npz_c, npz_f, spod_c):
    f = run(npz_f, order="F", num_modes=3, ddof=0)
    np.testing.assert_allclose(f.lam[:, 0], spod_c.lam[:, 0], rtol=1e-3)
    from modeflow._common import unflatten
    a = unflatten(spod_c.modes[5][:, :1].T, (10, 8), "C")[0]
    b = unflatten(f.modes[5][:, :1].T, (10, 8), "F")[0]
    assert abs(np.vdot(a, b)) / np.linalg.norm(a) / np.linalg.norm(b) > 0.999


def test_disk_backed_fourier_realizations_are_identical(npz_c, spod_c):
    d = run(npz_c, num_modes=3, ddof=0, memory_limit=1e-9)     # forces the on-disk path
    np.testing.assert_allclose(d.lam, spod_c.lam, rtol=1e-6, atol=1e-12)


def test_weights_scale_eigenvalues_not_modes(npz_c, spod_c, tmp_path):
    w = tmp_path / "area.npy"
    np.save(w, np.full((10, 8), 4.0))
    m = run(npz_c, num_modes=3, ddof=0, weights=w)
    np.testing.assert_allclose(m.lam[5:20, 0], 4.0 * spod_c.lam[5:20, 0], rtol=1e-3)
    a, b = m.modes[5][:, 0], spod_c.modes[5][:, 0]
    assert abs(np.vdot(a, b)) / np.linalg.norm(a) / np.linalg.norm(b) > 0.999   # same mode shape


@pytest.mark.parametrize("kw, msg", [
    (dict(nfft=5000), "larger than the number of snapshots"),
    (dict(nfft=1000, novlp=0), "at least 2"),
    (dict(nfft=250, novlp=250), "must be smaller than nfft"),
])
def test_invalid_welch_parameters(npz_c, kw, msg):
    with pytest.raises(ValueError, match=msg):
        run(npz_c, **kw)


@pytest.mark.parametrize("kw, msg", [
    (dict(ddof=2), "ddof"), (dict(window="blackman"), "window"), (dict(confidence=1.2), "confidence"),
    (dict(dx=0), "dx"), (dict(num_modes=0), "num_modes"), (dict(order="Q"), "order"),
])
def test_invalid_arguments(npz_c, kw, msg):
    with pytest.raises(ValueError, match=msg):
        SpectralPOD(npz_c, dt=DT, **kw)


def test_mat_input_and_missing_component(mat_c, npz_c):
    assert run(mat_c, num_modes=1).nblk == 11
    with pytest.raises(ValueError, match="not in piv_c.npz"):
        run(npz_c, component="V")


def test_cli_save_and_replot(npz_c, tmp_path):
    main(["save", "-i", str(npz_c), "-o", str(tmp_path / "out"), "-t", str(DT), "--nfft", str(NFFT),
          "-m", "2", "--dpi", "50", "--no-progress"])
    out = next((tmp_path / "out").glob("piv_c_*/U"))
    for name in ("SPOD_modes.npy", "SPOD_spectrum.npz", "SPOD_spectrum.csv", "SPOD_spectrum.png",
                 "SPOD_low_rank.png", "SPOD_info.npz", "SPOD_mean.npy"):
        assert (out / name).exists(), name
    assert list(out.glob("SPOD_mode1_f*Hz.png")) and list(out.glob("SPOD_mode2_f*Hz.png"))
    assert np.load(out / "SPOD_modes.npy").shape == (126, 80, 2)           # (n_freq, N, n_modes)
    main(["replot", "-p", str(out), "--freqs", "5", "-m", "1", "-o", str(tmp_path / "sel" / "modes"),
          "--dpi", "50", "--no-progress"])
    arr = np.load(next((tmp_path / "sel" / "modes").glob("SPOD_mode1_f*Hz.npy")))
    assert arr.shape == (10, 8) and np.iscomplexobj(arr)                   # 2D mode (nx, ny)
    assert next((tmp_path / "sel" / "modes").glob("SPOD_mode1_f*Hz.png")).exists()


def test_cli_errors_leave_no_output(npz_c, tmp_path, capsys):
    with pytest.raises(SystemExit):
        main(["save", "-i", str(npz_c), "-o", str(tmp_path / "o"), "-t", str(DT), "--nfft", "9999"])
    assert "larger than the number of snapshots" in capsys.readouterr().err
    assert not (tmp_path / "o").exists()
