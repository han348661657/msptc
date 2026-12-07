"""Fetch NASA POWER hourly data (2001-2024) for Golmud and convert to TMY3 CSV.

Usage (repository root):
    python3 -m scripts.run_paper_a_r1_fetch_power
"""
from datetime import datetime, timedelta, timezone
from pathlib import Path
import csv
import json
import time
import urllib.request

import numpy as np
import pandas as pd

from msptc.weather import load_tmy3

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / 'data/nasa_power/raw'
OUT_DIR = ROOT / 'data/nasa_power'
SUMMARY_CSV = ROOT / 'results/paper_a_energies_r1/p0/power-years-summary.csv'
LAT = 36.42
LON = 95.22
ELEV = 2801
TZ_HOURS = 8
YEARS = list(range(2001, 2025))
PARAMS = 'ALLSKY_SFC_SW_DNI,ALLSKY_SFC_SW_DWN,ALLSKY_SFC_SW_DIFF,T2M,WS10M,PS'


def fetch_year_raw(year: int) -> dict:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    raw_path = RAW_DIR / f'power_{year}.json'
    if raw_path.exists() and raw_path.stat().st_size > 1000:
        return json.loads(raw_path.read_text(encoding='utf-8'))
    start = f'{year}0101' if year == 2001 else f'{year - 1}1231'
    end = f'{year}1231'
    url = (
        'https://power.larc.nasa.gov/api/temporal/hourly/point'
        f'?parameters={PARAMS}&community=RE&longitude={LON}&latitude={LAT}'
        f'&start={start}&end={end}&time-standard=UTC&format=JSON'
    )
    last_err = None
    for attempt in range(4):
        try:
            req = urllib.request.Request(url, headers={'User-Agent': 'msptc-research/1.0'})
            with urllib.request.urlopen(req, timeout=60) as resp:
                data = json.loads(resp.read().decode('utf-8'))
            if 'properties' not in data or 'parameter' not in data['properties']:
                raise RuntimeError(f'Unexpected POWER response for {year}: {data.get("messages")}')
            raw_path.write_text(json.dumps(data), encoding='utf-8')
            return data
        except Exception as exc:
            last_err = exc
            time.sleep(2.0 * (attempt + 1))
    raise RuntimeError(f'Failed to fetch NASA POWER for {year}: {last_err}')


def _clean_series(values: list[float]) -> tuple[np.ndarray, int]:
    arr = np.array(values, dtype=float)
    bad = ~np.isfinite(arr) | (arr <= -900.0)
    n_bad = int(bad.sum())
    if n_bad > 0:
        idx = np.arange(len(arr))
        good = ~bad
        if not good.any():
            raise RuntimeError('All values missing in series')
        arr[bad] = np.interp(idx[bad], idx[good], arr[good])
    return arr, n_bad


def convert_year(year: int, data: dict) -> tuple[Path, dict]:
    p = data['properties']['parameter']
    keys = sorted(p['ALLSKY_SFC_SW_DNI'].keys())
    utc_map = {}
    for k in keys:
        dt_utc_start = datetime.strptime(k, '%Y%m%d%H').replace(tzinfo=timezone.utc)
        utc_map[dt_utc_start] = {
            'dni': float(p['ALLSKY_SFC_SW_DNI'][k]),
            'ghi': float(p['ALLSKY_SFC_SW_DWN'][k]),
            'dhi': float(p['ALLSKY_SFC_SW_DIFF'][k]),
            'tdry': float(p['T2M'][k]),
            'wspd': float(p['WS10M'][k]),
            'ps_kpa': float(p['PS'][k]),
        }

    # Build exact 8760 local-standard-time hours (interval-ending H=1..24, dropping Feb 29).
    local_slots = []
    cur = datetime(year, 1, 1, 0, 30)
    end = datetime(year + 1, 1, 1, 0, 30)
    while cur < end:
        if not (cur.month == 2 and cur.day == 29):
            local_slots.append(cur)
        cur += timedelta(hours=1)
    assert len(local_slots) == 8760, f'{year}: expected 8760 slots, got {len(local_slots)}'

    rows_raw = {k: [] for k in ['dni', 'ghi', 'dhi', 'tdry', 'wspd', 'ps_kpa']}
    boundary_filled = 0
    for loc_mid in local_slots:
        utc_start = (loc_mid - timedelta(hours=TZ_HOURS, minutes=30)).replace(tzinfo=timezone.utc)
        rec = utc_map.get(utc_start)
        if rec is None:
            # 2001-01-01 00:00..07:00 UTC+8 falls on 2000-12-31 UTC (before POWER hourly start).
            # Substitute same-local-nighttime hours from 2001-01-01 16:00..23:00 UTC.
            alt_utc = utc_start + timedelta(days=1)
            rec = utc_map[alt_utc]
            boundary_filled += 1
        for k in rows_raw:
            rows_raw[k].append(rec[k])

    cleaned = {}
    missing_counts = {}
    for k, vals in rows_raw.items():
        cleaned[k], missing_counts[k] = _clean_series(vals)
    max_missing = max(missing_counts.values())
    if max_missing > 0.02 * 8760:
        raise RuntimeError(f'Year {year} exceeds 2% missing threshold: {missing_counts}')

    out_csv = OUT_DIR / f'golmud_{year}_tmy3.csv'
    with out_csv.open('w', newline='', encoding='utf-8') as f:
        w = csv.writer(f)
        w.writerow(['Source', 'Location ID', 'City', 'State', 'Country',
                    'Latitude', 'Longitude', 'Time Zone', 'Elevation', '', '', '', '', ''])
        w.writerow(['NASA_POWER', '', 'GeErMu', 'QingHai', 'CN',
                    LAT, LON, TZ_HOURS, ELEV, '', '', '', '', ''])
        w.writerow(['Year', 'Month', 'Day', 'Hour', 'GHI', 'DNI', 'DHI',
                    'Tdry', 'Twet', 'RH', 'Pres', 'Wspd', 'Wdir', 'Albedo'])
        for i, loc_mid in enumerate(local_slots):
            w.writerow([
                loc_mid.year,
                loc_mid.month,
                loc_mid.day,
                loc_mid.hour + 1,
                round(float(max(0.0, cleaned['ghi'][i])), 2),
                round(float(max(0.0, cleaned['dni'][i])), 2),
                round(float(max(0.0, cleaned['dhi'][i])), 2),
                round(float(cleaned['tdry'][i]), 2),
                0.0,
                0.0,
                round(float(cleaned['ps_kpa'][i]) * 10.0, 2),
                round(float(max(0.0, cleaned['wspd'][i])), 2),
                0.0,
                0.2,
            ])

    # Verify via load_tmy3
    tmy = load_tmy3(str(out_csv))
    assert len(tmy.records) == 8760
    dnis = np.array([r.dni for r in tmy.records])
    temps = np.array([r.t_amb_C for r in tmy.records])
    return out_csv, {
        'source': 'NASA_POWER',
        'year': year,
        'annual_dni_kWh_m2': round(float(dnis.sum() / 1000.0), 2),
        't_mean_C': round(float(temps.mean()), 2),
        't_min_C': round(float(temps.min()), 2),
        'hours_below_0C': int((temps < 0.0).sum()),
        'missing_hours_max_col': int(max_missing),
        'boundary_filled_hours': int(boundary_filled),
    }


def write_readme(df: pd.DataFrame):
    readme = OUT_DIR / 'README.md'
    tmy_row = df[df['source'] == 'TMY_Solargis'].iloc[0]
    p_rows = df[df['source'] == 'NASA_POWER']
    text = f"""# NASA POWER Multi-Year Hourly Weather Data for Golmud (2001–2024)

## Purpose
Supplementary inter-annual and extreme-cold sensitivity dataset for Paper A (`energies-4709879`),
addressing Reviewer 1 (`R1-11`) and Reviewer 2 (`R2-5.8`, `R2-6.2`).

## Source & License
- **Provider**: NASA Prediction Of Worldwide Energy Resources (POWER) Project, Hourly Point API v2.10.5 (`MERRA2` / `SYN1DEG` / `POWER`).
- **Coordinates**: Latitude `{LAT}° N`, Longitude `{LON}° E` (matching the site coordinates used in `CHN_QH_GEERMU_TMY3.csv` solar geometry; POWER grid cell elevation reported as 2834.28 m; TMY3 header elevation kept at `{ELEV}` m to match plant air-density setting).
- **Parameters**: `ALLSKY_SFC_SW_DNI`, `ALLSKY_SFC_SW_DWN`, `ALLSKY_SFC_SW_DIFF`, `T2M`, `WS10M`, `PS`.
- **Terms & Citation**: NASA POWER data are openly available without redistribution restrictions (public domain / NASA Open Data Policy). Cite NASA/POWER CERES/MERRA2 Native Resolution Hourly Data.

## Timestamp & Format Conversion
1. API queried with `time-standard=UTC` (`YYYYMMDDHH` keys denote 1-hour mean over `[HH:00, HH+1:00)` UTC, midpoint `HH:30` UTC).
2. Shifted by `+8 h` (`UTC+8`, China Standard Time) to local interval midpoint `local_mid`, and written in TMY3 interval-ending convention (`Hour = local_mid.hour + 1`, `1..24`) so `msptc.weather.load_tmy3()` reconstructs the exact UTC midpoints.
3. Leap day (29 February) is omitted in leap years to maintain a uniform 8760-hour calendar year.
4. For 2001 only, the first 8 local nighttime hours (`2001-01-01 00:00–07:00 UTC+8`, corresponding to `2000-12-31 16:00–23:00 UTC`, prior to POWER hourly start `2001-01-01`) were filled from `2001-01-01 16:00–23:00 UTC` (all nighttime, `DNI = 0`).
5. Maximum missing hours across all years and variables: `{int(p_rows['missing_hours_max_col'].max())}` / 8760.

## Comparison Against Reference Solargis TMY
- **Solargis TMY**: Annual DNI = `{tmy_row['annual_dni_kWh_m2']}` kWh/m², mean $T_{{\\text{{amb}}}}$ = `{tmy_row['t_mean_C']}` °C, min $T_{{\\text{{amb}}}}$ = `{tmy_row['t_min_C']}` °C, hours `< 0 °C` = `{int(tmy_row['hours_below_0C'])}`.
- **NASA POWER (2001–2024)**: Annual DNI range `{p_rows['annual_dni_kWh_m2'].min():.1f}`–`{p_rows['annual_dni_kWh_m2'].max():.1f}` kWh/m² (mean `{p_rows['annual_dni_kWh_m2'].mean():.1f}`), mean $T_{{\\text{{amb}}}}$ range `{p_rows['t_mean_C'].min():.2f}`–`{p_rows['t_mean_C'].max():.2f}` °C, min $T_{{\\text{{amb}}}}$ down to `{p_rows['t_min_C'].min():.2f}` °C, hours `< 0 °C` range `{int(p_rows['hours_below_0C'].min())}`–`{int(p_rows['hours_below_0C'].max())}`.
"""
    readme.write_text(text, encoding='utf-8')


def main():
    SUMMARY_CSV.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    tmy = load_tmy3(str(ROOT / 'data/CHN_QH_GEERMU_TMY3.csv'))
    tmy_dnis = np.array([r.dni for r in tmy.records])
    tmy_temps = np.array([r.t_amb_C for r in tmy.records])
    rows.append({
        'source': 'TMY_Solargis',
        'year': 'TMY',
        'annual_dni_kWh_m2': round(float(tmy_dnis.sum() / 1000.0), 2),
        't_mean_C': round(float(tmy_temps.mean()), 2),
        't_min_C': round(float(tmy_temps.min()), 2),
        'hours_below_0C': int((tmy_temps < 0.0).sum()),
        'missing_hours_max_col': 0,
        'boundary_filled_hours': 0,
    })

    for y in YEARS:
        print(f'Fetching/converting {y}...', flush=True)
        data = fetch_year_raw(y)
        _, stats = convert_year(y, data)
        rows.append(stats)
        time.sleep(0.3)

    df = pd.DataFrame(rows)
    df.to_csv(SUMMARY_CSV, index=False)
    write_readme(df)
    print(df.to_string(index=False))


if __name__ == '__main__':
    main()
