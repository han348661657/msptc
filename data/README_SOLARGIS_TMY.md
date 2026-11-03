# SolarGIS TMY Input

This repository does not redistribute the original hourly SolarGIS TMY weather file. Keep any licensed TMY file local and do not commit it.

## Why the raw file is excluded

Paper A uses a Golmud TMY weather file for the realistic annual and freeze-protection cases. SolarGIS data services are licensed data products; under the public SolarGIS terms, acquired Data is for the customer's own internal use and the original Data may not be published, transferred, or made available to third parties. The public reproducibility package therefore includes code, configuration, generated figures, and derived source tables, but excludes the raw hourly TMY file.

SolarGIS terms: https://solargis.com/legal/general-sales-terms

## Expected local path

Place an authorized TMY3-format file at:

```text
data/CHN_QH_GEERMU_TMY3.csv
```

or pass a different file explicitly:

```bash
python -m scripts.run_system_annual --weather tmy --tmy-file /path/to/authorized_tmy.csv
python -m scripts.run_lcoe_honest --outdir results/paper_a
```

The default path is ignored by git so that the licensed input is not accidentally published.

## Required TMY3 fields

The parser expects a TMY3-style CSV with:

- Row 1 metadata labels, including `City`, `Latitude`, `Longitude`, `Time Zone`, and `Elevation`
- Row 2 metadata values for the same labels
- Row 3 column names
- Hourly records after row 3

Required hourly columns:

```text
Year,Month,Day,Hour,DNI,Tdry,Wspd
```

Additional columns such as `GHI`, `DHI`, `Twet`, `RH`, `Pres`, `Wdir`, and `Albedo` may be present and are ignored by the current parser.

## Paper wording

Paper A should cite the TMY-derived analyses as derived from SolarGIS data services and should not imply that the raw hourly data are archived. The required source attribution should follow the data license, including the actual delivery year where applicable:

```text
Data services © [delivery year] Solargis
```

The derived Paper A tables and figures remain open in `results/paper_a/`; exact reruns of TMY-dependent cases require an authorized local TMY file.
