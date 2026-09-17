# Paper B R1 research artifacts

Local version: R1-format-20260917. GitHub tag `paper-b-r1-20260917`.
Repository: https://github.com/han348661657/msptc
Concept DOI (all versions): https://doi.org/10.5281/zenodo.20896806
Earlier version 1.0.0: https://doi.org/10.5281/zenodo.20896807

Extract PaperB-R1-source.zip and PaperB-R1-data.zip into the same empty directory,
preserving paths; extract PaperB-R1-manuscript.zip there for the manuscript/ folder.
The per-package MANIFEST.json and SHA256SUMS.txt are package-specific: keep copies
before combining directories. No review correspondence is included.

Python 3 with NumPy, SciPy, pandas, matplotlib, PyYAML and pytest is needed.
The supplied pyproject.toml/requirements files, when present, define project dependencies.
The preserved ENVIRONMENT.json records the locally installed versions used for
the existing workflow. It is an environment record, not a new computation result.
From the combined root:

```
python -m scripts.run_paper_b_theory --plots-only
python -m scripts.build_theory_validation_figure --output-dir output/rebuilt
python -m pytest tests/test_theory_response.py tests/test_optics_soltrace.py tests/test_run_paper_b_revision.py tests/test_run_soltrace_validation.py -o addopts= -q
```

These read the supplied analytical tables and raw Monte Carlo records. Run in an
extracted working copy: the first command refreshes figures in results/paper_b_theory.
To recompute analytical tables, omit --plots-only in the first command.
New ray tracing requires the external SolTrace runtime identified in the supplied
metadata; that runtime is not redistributed.

Build manuscript PDFs inside manuscript/ with:
```
latexmk -pdf -interaction=nonstopmode -halt-on-error manuscript-clean.tex
latexmk -pdf -interaction=nonstopmode -halt-on-error Supplementary-theory.tex
```

Source code retains its existing MIT license. The MIT license does not cover the
manuscript or data directories; those materials follow the journal and archive
terms selected by the authors.
