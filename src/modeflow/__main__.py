"""``python -m pymodeflow`` prints the available tools."""

from ._common import __version__

print(f"""pymodeflow {__version__}

  snap-pod   snapshotPOD         (also: python3 -m modeflow.snap_pod)
  spod       spectralPOD         (also: python3 -m modeflow.spod)
  dmd        DMD                 (also: python3 -m modeflow.dmd)

Run `snap-pod --help` or `spod --help`. Documentation: see README.md.""")
