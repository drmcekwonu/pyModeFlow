"""Quick start: synthetic PIV-like data -> snapshot POD and spectral POD (Python API).

Run:  python examples/quickstart.py          (writes ./quickstart_results/)
"""

import matplotlib

matplotlib.use("Agg")

import numpy as np

from modeflow import DMD, SnapshotPOD, SpectralPOD
from modeflow.synthetic import save_synthetic_npz

nx, ny, nt, dt = 60, 40, 5001, 0.002          # data matrix is [N, Nt] = [2400, 5001], fs = 500 Hz
src = save_synthetic_npz("synthetic_piv.npz", nx=nx, ny=ny, nt=nt, dt=dt)   # tones at 5 Hz and 12 Hz

# --- snapshot POD -------------------------------------------------------------------------
snpod = SnapshotPOD(src, dt=dt, num_modes=4, order="C", target_dir="quickstart_results",
                  save_results=True, progress=False)
snpod.fit()
print("optimal POD rank (99 % energy):", snpod.r)

# --- spectral POD (Welch) -----------------------------------------------------------------
spod = SpectralPOD(src, dt=dt, nfft=256, num_modes=3, order="C", target_dir="quickstart_results",
                   save_results=True, progress=False)
spod.fit()
j = int(np.argmax(spod.lam[1:, 0])) + 1
print(f"leading SPOD peak at {spod.freq[j]:.2f} Hz, lambda_1/sum = {spod.lam[j, 0] / spod.lam[j].sum():.2f}")
print("spatial mode at that frequency has shape", spod.modes[j][:, 0].reshape(nx, ny).shape)


# --- DMD ---------------------------------------------------------------------------------
dmd = DMD(src, dt=dt, rank=4, order="C", target_dir="quickstart_results", save_results=True, progress=False)
dmd.fit()
print("\n   #   freq [Hz]  growth [1/s]   |lambda|     amplitude")
for i in range(dmd.r):
    print(f"{i + 1:4d} {dmd.freq[i]:11.5g} {dmd.growth[i]:13.5g} {abs(dmd.lam[i]):10.6f} {dmd.amp[i]:13.5g}")

