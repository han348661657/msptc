# NASA POWER Multi-Year Hourly Weather Data for Golmud (2001–2024)

## Purpose
Supplementary inter-annual and extreme-cold sensitivity dataset for Paper A (`energies-4709879`),
addressing Reviewer 1 (`R1-11`) and Reviewer 2 (`R2-5.8`, `R2-6.2`).

## Source & License
- **Provider**: NASA Prediction Of Worldwide Energy Resources (POWER) Project, Hourly Point API v2.10.5 (`MERRA2` / `SYN1DEG` / `POWER`).
- **Coordinates**: Latitude `36.42° N`, Longitude `95.22° E` (matching the site coordinates used in `CHN_QH_GEERMU_TMY3.csv` solar geometry; POWER grid cell elevation reported as 2834.28 m; TMY3 header elevation kept at `2801` m to match plant air-density setting).
- **Parameters**: `ALLSKY_SFC_SW_DNI`, `ALLSKY_SFC_SW_DWN`, `ALLSKY_SFC_SW_DIFF`, `T2M`, `WS10M`, `PS`.
- **Terms & Citation**: NASA POWER data are openly available without redistribution restrictions (public domain / NASA Open Data Policy). Cite NASA/POWER CERES/MERRA2 Native Resolution Hourly Data.

## Timestamp & Format Conversion
1. API queried with `time-standard=UTC` (`YYYYMMDDHH` keys denote 1-hour mean over `[HH:00, HH+1:00)` UTC, midpoint `HH:30` UTC).
2. Shifted by `+8 h` (`UTC+8`, China Standard Time) to local interval midpoint `local_mid`, and written in TMY3 interval-ending convention (`Hour = local_mid.hour + 1`, `1..24`) so `msptc.weather.load_tmy3()` reconstructs the exact UTC midpoints.
3. Leap day (29 February) is omitted in leap years to maintain a uniform 8760-hour calendar year.
4. For 2001 only, the first 8 local nighttime hours (`2001-01-01 00:00–07:00 UTC+8`, corresponding to `2000-12-31 16:00–23:00 UTC`, prior to POWER hourly start `2001-01-01`) were filled from `2001-01-01 16:00–23:00 UTC` (all nighttime, `DNI = 0`).
5. Maximum missing hours across all years and variables: `0` / 8760.

## Comparison Against Reference Solargis TMY
- **Solargis TMY**: Annual DNI = `1898.18` kWh/m², mean $T_{\text{amb}}$ = `7.05` °C, min $T_{\text{amb}}$ = `-18.8` °C, hours `< 0 °C` = `2550`.
- **NASA POWER (2001–2024)**: Annual DNI range `1681.5`–`2291.6` kWh/m² (mean `1904.6`), mean $T_{\text{amb}}$ range `5.83`–`7.80` °C, min $T_{\text{amb}}$ down to `-21.19` °C, hours `< 0 °C` range `2506`–`3016`.
