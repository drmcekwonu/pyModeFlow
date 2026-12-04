# Roadmap and ideas for future development

Contributions are welcome, see `CONTRIBUTING.md`. Items are ordered roughly by priority; none is promised.

## Near term (0.2.x)
- **`modeflow.dmd`**: dynamic mode decomposition (exact DMD, growth rates, frequencies, reconstruction and
  prediction) with the same data convention. A standalone script already exists and only needs moving into the package.
- A single umbrella command `modeflow <tool> ...` and shell completion.
- Block-mean subtraction option for SPOD, and a unified default `--order` for all tools.

## Medium term
- SPOD with several variables at once (u and v, TKE norm), including the compressible energy norm.
- Streaming / online SPOD (Schmidt & Towne 2019) for data that do not fit on disk.
- Time-domain reconstruction from SPOD expansion coefficients.
- Readers for more formats (HDF5, NetCDF, DaVis/PIVlab exports).
- Parallel frequency loop (`joblib`/`multiprocessing`).

## Documentation and project
- Published docs site (`mkdocs gh-deploy`), a gallery with real PIV data, a JOSS paper.
- Type hints and `mypy` in CI.
