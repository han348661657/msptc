# Paper A reproducibility package

**How Low Must a Nitrate Salt's Freezing Limit Be? An Oil–Salt Parity Target for Cold-Site Parabolic-Trough Plants**  
Energies manuscript energies-4709879 · release tag `paper-a-energies-r1`

Extract the source and data ZIP files into the same empty directory. Run the following commands there using Python 3.13. The dependency versions were checked with CPython 3.13 on macOS arm64.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pytest
python -m scripts.build_paper_a_r1_figures
```

The figure command rebuilds the 11 main figures and Figure S1 from the archived calculation tables. It writes PDFs to `docs/papers/paper-a-altitude-4E/revision-energies-20261125/current/` and PNGs and a figure manifest to `results/paper_a_energies_r1/p4_figures/`. Use a working copy to retain the exact archived figures. File metadata can differ between regenerated and archived PDFs.

The reference setup and 350 MW cost inputs are in `config/`. The revision model and cost functions are in `msptc/paper_a_revision.py` and `msptc/paper_a_cost_basis.py`. The T1–T4 scripts and PySAM comparison code are included for inspection and for researchers with the corresponding local dependencies and inputs. The legacy core physical runner enforces a historical model fingerprint. The package verifies figure regeneration from saved results and a public-weather annual run. Full licensed-weather sweeps and a new PySAM benchmark are outside that verification.

## Run an annual case with public weather

```bash
python -m scripts.run_system_annual --weather tmy --altitude \
  --year 2015 --tmy-file data/nasa_power/golmud_2015_tmy3.csv \
  --outdir run-example-2015
```

This example runs the annual system entry point on the 2015 NASA POWER series. Its outputs describe a different weather input from the licensed Solargis reference case. The archive includes all 24 converted NASA POWER years (2001–2024). Run `python -m scripts.run_paper_a_r1_fetch_power` to retrieve and convert the hourly inputs again. See `data/nasa_power/README.md` for provenance and timestamps and `DATA-README.md` for the archived data inventory.

The software is distributed under the MIT license in `LICENSE`. Quantitative outputs remain conditional on the archived configuration and weather inputs.
