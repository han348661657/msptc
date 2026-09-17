# Paper B R1 Reproducibility Manifest

This directory is the R1 analytical and numerical evidence package for
SEJ-D-26-03033. It contains no Paper A heat-loss, annual-performance, or
economic output.

## Inputs and runners

- Analysis configuration: `config/paper_b_r1.json`
- Base optical configuration: `config/default.json`
- Analytical/figure runner: `scripts/run_paper_b_revision.py`
- SolTrace runner: `scripts/run_soltrace_validation.py`
- SolTrace adapter: `msptc/optics/soltrace.py`

Analytical package:

```bash
python -m scripts.run_paper_b_revision \
  --analysis-config config/paper_b_r1.json \
  --soltrace-dir results/paper_b/soltrace \
  --outdir results/paper_b
```

Official PySolTrace/coretrace package:

```bash
python -m scripts.run_soltrace_validation \
  --analysis-config config/paper_b_r1.json \
  --soltrace-api "$SOLTRACE_API_DIR" \
  --outdir results/paper_b/soltrace --strict
```

## Figures in manuscript order

| Figure | Vector/raster source | Content |
|---|---|---|
| 1 | `Figure_00_geometry_schematic.pdf/.png` | Trough geometry and error cone |
| 2 | `Figure_01_gamma_vs_aperture.pdf/.png` | Static intercept, 70/80/90 mm |
| 3 | `Figure_02_soltrace_validation.pdf/.png` | Analytical--SolTrace and residuals |
| 4 | `Figure_03_altitude_wind_synergy.pdf/.png` | 2x3 absolute/relative altitude gain |
| 5 | `Figure_04_joint_sensitivity_tornado.pdf/.png` | 243-case factor mean-effect ranges |

All PDF artwork uses embedded TrueType fonts. Figures have no internal title or
boxed legend.

## Tables

| File | Rows/use |
|---|---|
| `Table_01_static_aperture.csv` | continuous aperture x 3 receiver diameters |
| `Table_02_joint_scenario_sensitivity.csv` | 243 five-factor cases, 3 error combinations |
| `soltrace/Table_03_soltrace_runs.csv` | 60 fixed-seed formal runs |
| `soltrace/Table_03_soltrace_validation.csv` | 12 case means/CI/residuals |
| `Table_04_rim_angle_sensitivity.csv` | 75/80/85 degree cases |
| `Table_05_parameter_register.csv` | units, ranges, provenance/evidence |
| `Table_06_industry_consistency.csv` | NR/UV industrial-source evidence register; no calibrated gravity slope |

## SolTrace evidence

- `soltrace/decks/*.stinput`: 12 independently reusable official input decks.
- `soltrace/runtime-metadata.json`: UTC run date, Python/packages, runtime paths,
  and SHA-256 hashes for `pysoltrace.py` and `coretrace_api.so`.
- `soltrace/acceptance.json`: convergence, closure, residual, RMSE, and trend
  checks. Formal result: all checks passed.
- Seeds: 26091--26095; 500,000 effective mirror hits per seed; selected
  convergence case repeated at 1,000,000 hits.

## Acceptance snapshot

| Check | Requirement | Result |
|---|---:|---:|
| 500k-to-1M change | <= `2e-4` | `1.53e-4` |
| closure | <= `1e-4` | `1.11e-16` |
| max analytical residual | <= `2e-3` | `1.83e-4` |
| RMSE | <= `1e-3` | `1.35e-4` |

The planned release tag is `paper-b-v1.1.0`. It must be created only after the
final clean source commit; this manifest does not claim that the tag or a Zenodo
update already exists.

## Audit update — 2026-09-07

- The 60 formal runs and recorded one-million-hit check are preserved from the
  original numerical run; they were not rerun in this audit.
- All 12 summary intervals now use Student t with four degrees of freedom
  (2.7764451052 times SEM), replacing the previous 1.96 multiplier. This is
  sampling uncertainty of the prescribed-input case mean, not structural uncertainty.
- All mean residuals are positive. The non-monotonic three-point subset check
  does not establish absence of systematic bias. The doubling check is one
  case and one seed; closure is complementary counting, not physical validation.
- 50 relevant local tests passed (including shared plotting-helper regression; one existing tight_layout warning). An independent aperture-coordinate quadrature
  check of 1,458 intercept values differs from the production integral by at
  most 9.475e-7. The original runtime hashes were rechecked against Henry.
- The final clean and marked manuscripts have 15 pages. Graphs use open axes,
  unboxed legends, and corrected sampling bars. The marked version highlights
  added/rewritten paragraphs relative to the frozen submission and adds
  reviewer/comment margin annotations, including front matter and floats.
- The seven-part audit, English response, final page map, supplementary S1/S2,
  AI activity register, and unresolved structural-validation task are under
  `output/paper_b_round2_audit/delivery`.
- Only v1.0.0 is currently public. The version-specific old Zenodo DOI is
  10.5281/zenodo.20896807; it is not an R1 archive. The planned R1 tag remains
  uncreated. Exact final source scope and publication require author action.
