# Paper A TSEP 2026: code and derived results

This snapshot accompanies “How low must the freezing limit of a nitrate salt be? Freeze-protection cost sets the oil–salt parity boundary for cold-site parabolic-trough plants”. It contains the Paper A model, configuration, selected derived tables and provenance, manuscript and analysis scripts. The calculation fingerprint is `d994a0dfa59e077a8a18094f9459536097cddddf38dbdb09a661129382ce41f5`.

The licensed Golmud SolarGIS hourly TMY is **not included**. The original input has SHA-256 `473c93e3b1a7e8311236a8f5fbc8338fe5b9bc743ed85217670e5e593f4a2925`. Exact reproduction of weather-dependent calculations requires an independently licensed copy of that file; an alternative TMY provides a different-weather calculation, not exact reproduction. See `data/README_SOLARGIS_TMY.md`.

- Model: `msptc/paper_a_revision.py` and the other `msptc/` modules.
- Input configuration: `config/default.json`.
- Run and analysis scripts: `scripts/*paper_a*.py`; the runner accepts `--tmy-file`. Run `python -m scripts.run_paper_a_revision --help` for options. Annual runs can be computationally intensive.
- Derived results and provenance: `results/paper_a_revision/`, including the reported 1 h storage-cost scan and physical library. Intermediate hourly field caches are not included.
- Manuscript, figures, and the ternary-window and inventory calculations: `docs/papers/paper-a-altitude-4E/submission-tsep-202611/`.

The dependency check `python -m scripts.paper_a_dependencies --check` requires the original licensed weather file at `data/CHN_QH_GEERMU_TMY3.csv`. It verifies the recorded fingerprint and selected input/output hashes; it is not a substitute for independent experimental validation. In the preparation environment (Python 3.13; NumPy 2.4.4, pandas 3.0.2, SciPy 1.17.1, Matplotlib 3.10.9), this check passed and 57 targeted model and cost-analysis tests passed. The manuscript documents the assumptions and limitations of the modeled scenarios.

The repository's existing LICENSE applies to code. The manuscript and figures are provided under CC BY-NC-ND 4.0; see https://creativecommons.org/licenses/by-nc-nd/4.0/.
