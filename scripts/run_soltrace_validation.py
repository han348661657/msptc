"""Run the Paper B R1 PySolTrace validation matrix.

This script is intentionally separate from the analytical paper-figure runner:
it requires an external official PySolTrace/coretrace runtime and records that
runtime's hashes in the result package.
"""
import argparse
import hashlib
import importlib.metadata
import json
import math
import os
import platform
import sys

import numpy as np
import pandas as pd

# Two-sided Student interval for the configured five independent seed runs.
# The standard deviation is estimated from those runs, not known a priori.
T95_DF4 = 2.7764451051977987

from msptc.atmosphere import AirProperties
from msptc.io import load_config
from msptc.optics.intercept import intercept_factor, sigma_total
from msptc.optics.soltrace import SolTraceAdapter
from msptc.optics.wind_deflection import sigma_slope_wind


def _read_json(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as stream:
        return json.load(stream)


def _sha256(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _runtime_metadata(soltrace_api_dir: str) -> dict:
    api_dir = os.path.abspath(os.path.expanduser(soltrace_api_dir))
    pysoltrace_path = os.path.join(api_dir, "pysoltrace.py")
    library_names = ["coretrace_api.so", "coretrace_api.dll", "coretrace_api.dylib"]
    library_path = next(
        (os.path.join(api_dir, name) for name in library_names
         if os.path.isfile(os.path.join(api_dir, name))),
        None,
    )
    if not os.path.isfile(pysoltrace_path) or library_path is None:
        raise RuntimeError(f"Incomplete PySolTrace runtime in {api_dir}")
    packages = {}
    for name in ("numpy", "pandas", "matplotlib"):
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = "not-installed"
    return {
        "created_utc": pd.Timestamp.now(tz="UTC").isoformat(),
        "platform": platform.platform(),
        "python": sys.version,
        "packages": packages,
        "pysoltrace_path": pysoltrace_path,
        "pysoltrace_sha256": _sha256(pysoltrace_path),
        "coretrace_path": library_path,
        "coretrace_sha256": _sha256(library_path),
    }


def _case_inputs(case: dict, base_cfg: dict, r1_cfg: dict) -> dict:
    analysis = r1_cfg["analysis"]
    central = analysis["central"]
    error_budget = dict(base_cfg["optics"]["error_budget"])
    error_budget["sigma_slope_grav_mrad"] = central["sigma_slope_grav_mrad"]
    slope_wind_mrad = 0.0
    elevation_m = case.get("elevation_m")
    if case["group"] == "wind":
        rho = AirProperties(float(elevation_m)).rho(central["temperature_C"])
        slope_wind_mrad = 1e3 * sigma_slope_wind(
            rho,
            central["wind_speed_ms"],
            case["aperture_m"],
            central["c_w_rad_pa"],
            central["aperture_exponent"],
            base_cfg["wind"]["w_ref_m"],
        )
    rim_angle_deg = case.get("rim_angle_deg")
    focal_m = float(case["focal_m"])
    if rim_angle_deg is not None:
        focal_m = float(case["aperture_m"]) / (
            4.0 * math.tan(math.radians(float(rim_angle_deg)) / 2.0)
        )
    slope_total_mrad = math.hypot(
        error_budget["sigma_slope_grav_mrad"], slope_wind_mrad
    )
    sigma_total_rad = sigma_total(
        error_budget["sigma_sun_mrad"] * 1e-3,
        slope_total_mrad * 1e-3,
        error_budget["sigma_spec_mrad"] * 1e-3,
        error_budget["sigma_track_mrad"] * 1e-3,
    )
    analytical_gamma = intercept_factor(
        float(case["aperture_m"]),
        focal_m,
        float(case["receiver_diameter_mm"]) * 1e-3,
        sigma_total_rad,
    )
    return {
        "error_budget": error_budget,
        "slope_wind_mrad": slope_wind_mrad,
        "slope_total_mrad": slope_total_mrad,
        "focal_m": focal_m,
        "rim_angle_deg": rim_angle_deg,
        "elevation_m": elevation_m,
        "analytical_gamma": analytical_gamma,
    }


def _build_adapter(case: dict, inputs: dict, soltrace_api_dir: str) -> SolTraceAdapter:
    adapter = SolTraceAdapter(
        {
            "aperture_m": case["aperture_m"],
            "focal_m": case["focal_m"],
            "sca_length_m": 150.0,
        },
        {"d_abs_out_m": float(case["receiver_diameter_mm"]) * 1e-3},
        soltrace_api_dir=soltrace_api_dir,
    )
    adapter.build_intercept_model(
        inputs["error_budget"],
        slope_wind_mrad=inputs["slope_wind_mrad"],
        rim_angle_deg=inputs["rim_angle_deg"],
    )
    return adapter


def _monotonic_increase(values: np.ndarray) -> bool:
    return len(values) >= 3 and bool(np.all(np.diff(values) > 0.0))


def run_soltrace_validation(analysis_config: str = "config/paper_b_r1.json",
                            soltrace_api_dir: str | None = None,
                            outdir: str = "results/paper_b/soltrace",
                            strict: bool = False) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    r1_cfg = _read_json(analysis_config)
    base_cfg = load_config(r1_cfg["base_config"])
    api_dir = soltrace_api_dir or os.environ.get("SOLTRACE_API_DIR")
    if not api_dir:
        raise RuntimeError("Set SOLTRACE_API_DIR or pass --soltrace-api")
    api_dir = os.path.abspath(os.path.expanduser(api_dir))
    os.makedirs(outdir, exist_ok=True)
    deck_dir = os.path.join(outdir, "decks")
    os.makedirs(deck_dir, exist_ok=True)

    soltrace_cfg = r1_cfg["soltrace"]
    rows = []
    case_inputs = {}
    for case in r1_cfg["validation_cases"]:
        inputs = _case_inputs(case, base_cfg, r1_cfg)
        case_inputs[case["id"]] = inputs
        adapter = _build_adapter(case, inputs, api_dir)
        adapter.write_input(os.path.join(deck_dir, f"{case['id']}.stinput"))
        for seed in soltrace_cfg["seeds"]:
            result = adapter.run_intercept(
                seed=seed,
                num_ray_hits=soltrace_cfg["num_ray_hits"],
                nthread=soltrace_cfg["nthread"],
            )
            rows.append({
                "case_id": case["id"],
                "group": case["group"],
                "aperture_m": float(case["aperture_m"]),
                "focal_m": inputs["focal_m"],
                "receiver_diameter_mm": int(case["receiver_diameter_mm"]),
                "elevation_m": inputs["elevation_m"],
                "rim_angle_deg": inputs["rim_angle_deg"],
                "sigma_slope_wind_mrad": inputs["slope_wind_mrad"],
                "sigma_slope_total_mrad": inputs["slope_total_mrad"],
                "gamma_analytical": inputs["analytical_gamma"],
                **result.__dict__,
            })
            print(
                f"{case['id']} seed={seed} analytical={inputs['analytical_gamma']:.6f} "
                f"soltrace={result.gamma_soltrace:.6f} closure={result.closure_error:.2e}"
            )

    runs = pd.DataFrame(rows)
    summary_rows = []
    for case_id, group in runs.groupby("case_id", sort=False):
        if len(group) != 5:
            raise ValueError("The configured Student interval requires five seed replicates")
        first = group.iloc[0]
        mean = float(group["gamma_soltrace"].mean())
        std = float(group["gamma_soltrace"].std(ddof=1))
        sem = std / math.sqrt(len(group))
        summary_rows.append({
            "case_id": case_id,
            "group": first["group"],
            "aperture_m": first["aperture_m"],
            "focal_m": first["focal_m"],
            "receiver_diameter_mm": first["receiver_diameter_mm"],
            "elevation_m": first["elevation_m"],
            "rim_angle_deg": first["rim_angle_deg"],
            "sigma_slope_wind_mrad": first["sigma_slope_wind_mrad"],
            "sigma_slope_total_mrad": first["sigma_slope_total_mrad"],
            "gamma_analytical": first["gamma_analytical"],
            "gamma_soltrace_mean": mean,
            "gamma_soltrace_std": std,
            "gamma_soltrace_sem": sem,
            "ci95_low": mean - T95_DF4 * sem,
            "ci95_high": mean + T95_DF4 * sem,
            "residual_soltrace_minus_analytical": mean - first["gamma_analytical"],
            "max_closure_error": float(group["closure_error"].max()),
            "replicates": len(group),
            "ray_hits_per_replicate": int(group["num_ray_hits"].iloc[0]),
        })
    summary = pd.DataFrame(summary_rows)

    reference = next(
        (case for case in r1_cfg["validation_cases"]
         if case["id"] == "static_860_80"),
        r1_cfg["validation_cases"][0],
    )
    inputs = case_inputs[reference["id"]]
    convergence_adapter = _build_adapter(reference, inputs, api_dir)
    convergence_result = convergence_adapter.run_intercept(
        seed=soltrace_cfg["seeds"][0],
        num_ray_hits=soltrace_cfg["convergence_ray_hits"],
        nthread=soltrace_cfg["nthread"],
    )
    base_result = runs[
        (runs["case_id"] == reference["id"])
        & (runs["seed"] == soltrace_cfg["seeds"][0])
    ].iloc[0]
    convergence_delta = abs(
        convergence_result.gamma_soltrace - float(base_result["gamma_soltrace"])
    )

    residuals = summary["residual_soltrace_minus_analytical"].to_numpy(float)
    static_70 = summary[
        (summary["group"] == "static")
        & (summary["receiver_diameter_mm"] == 70)
    ].sort_values("aperture_m")
    static_860 = summary[
        (summary["group"] == "static")
        & (summary["aperture_m"] == 8.6)
    ].sort_values("receiver_diameter_mm")
    aperture_trend = _monotonic_increase(
        np.abs(static_70["residual_soltrace_minus_analytical"].to_numpy(float))
    )
    diameter_trend = _monotonic_increase(
        np.abs(static_860["residual_soltrace_minus_analytical"].to_numpy(float))
    )
    acceptance = {
        "convergence_case": reference["id"],
        "gamma_500k": float(base_result["gamma_soltrace"]),
        "gamma_1m": convergence_result.gamma_soltrace,
        "convergence_delta": convergence_delta,
        "max_closure_error": float(runs["closure_error"].max()),
        "max_absolute_model_delta": float(np.max(np.abs(residuals))),
        "rmse": float(np.sqrt(np.mean(residuals ** 2))),
        "absolute_residual_increases_with_aperture": aperture_trend,
        "absolute_residual_increases_with_diameter": diameter_trend,
    }
    acceptance["checks"] = {
        "convergence": convergence_delta <= soltrace_cfg["max_convergence_delta"],
        "closure": acceptance["max_closure_error"] <= soltrace_cfg["max_closure_error"],
        "max_delta": acceptance["max_absolute_model_delta"]
        <= soltrace_cfg["max_absolute_model_delta"],
        "rmse": acceptance["rmse"] <= soltrace_cfg["max_rmse"],
        "residual_trend": not (aperture_trend or diameter_trend),
    }
    acceptance["passed"] = all(acceptance["checks"].values())

    runs.to_csv(os.path.join(outdir, "Table_03_soltrace_runs.csv"), index=False)
    summary.to_csv(os.path.join(outdir, "Table_03_soltrace_validation.csv"), index=False)
    with open(os.path.join(outdir, "runtime-metadata.json"), "w", encoding="utf-8") as stream:
        json.dump(_runtime_metadata(api_dir), stream, indent=2, ensure_ascii=False)
    with open(os.path.join(outdir, "acceptance.json"), "w", encoding="utf-8") as stream:
        json.dump(acceptance, stream, indent=2, ensure_ascii=False)
    print(json.dumps(acceptance, indent=2))
    if strict and not acceptance["passed"]:
        raise RuntimeError("SolTrace validation acceptance criteria were not met")
    return runs, summary, acceptance


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run Paper B R1 SolTrace validation")
    parser.add_argument("--analysis-config", default="config/paper_b_r1.json")
    parser.add_argument("--soltrace-api", default=os.environ.get("SOLTRACE_API_DIR"))
    parser.add_argument("--outdir", default="results/paper_b/soltrace")
    parser.add_argument("--strict", action="store_true")
    args = parser.parse_args()
    run_soltrace_validation(
        analysis_config=args.analysis_config,
        soltrace_api_dir=args.soltrace_api,
        outdir=args.outdir,
        strict=args.strict,
    )
