# pyModeFlow

Modal decompositions of time-resolved experimental and schlieren image data: **snapshot POD** (`snap-pod`), **DMD** (`dmd`) and 
**spectral POD with Welch's method** (`spod`). All tools read the same `[N, Nt]` data files and write modes as 2D `(nx, ny)` fields.

- [Data format](data-format.md) - what the input files must contain
- [snap-pod](snap-pod.md) - snapshot POD
- [dmd](dmd.md) - Dynamic Mode Decomposition, DMD
- [spod](spod.md) - spectral POD (SPOD), algorithm and choice of spectral-estimation parameters
- [Python API](api.md)
- [Citing](citing.md) - how to cite the software and the methods
- [Releasing](releasing.md) and [Roadmap](roadmap.md)

```bash
pip install pymodeflow
python3 -m pymodeflow.synthetic synthetic_data.npz          # synthetic data with a known answer
python3 -m snap-pod save -i symthetic_data.npz -c U -t 0.002 -o results --order C
python3 -m spod save     -i synthetic_data.npz -c U -t 0.002 -o results --nfft 256
```


