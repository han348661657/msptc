"""Generate the analytical data package and five R1 figures for Paper B."""
import argparse
import itertools
import json
import math
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from msptc.atmosphere import AirProperties
from msptc.io import load_config
from msptc.optics.intercept import intercept_factor, sigma_total
from msptc.optics.wind_deflection import sigma_slope_wind
from scripts.run_paper_figures import _fig_geometry_schematic, _save, _setup_submission_font


def _submission_style():
    _setup_submission_font()
    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False,
                         "font.size": 12, "axes.labelsize": 12,
                         "xtick.labelsize": 12, "ytick.labelsize": 12,
                         "legend.fontsize": 12})


def _read_json(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as stream:
        return json.load(stream)


def _focal_for_rim(aperture_m: float, rim_angle_deg: float = 80.0) -> float:
    return aperture_m / (4.0 * math.tan(math.radians(rim_angle_deg) / 2.0))


def _apertures(grid: dict) -> np.ndarray:
    values = list(np.linspace(grid["min_m"], grid["max_m"], grid["count"]))
    values.extend(grid["include_m"])
    return np.array(sorted(set(round(float(value), 8) for value in values)))


def _gamma(base_cfg: dict, aperture_m: float, diameter_mm: int,
           elevation_m: float, wind_speed_ms: float, c_w: float,
           aperture_exp: float, slope_grav_mrad: float,
           scenario: str = "quadrature", rim_angle_deg: float = 80.0) -> float:
    eb = base_cfg["optics"]["error_budget"]
    rho = AirProperties(elevation_m).rho(20.0)
    wind_rad = sigma_slope_wind(
        rho, wind_speed_ms, aperture_m, c_w, aperture_exp,
        base_cfg["wind"]["w_ref_m"],
    )
    gravity_rad = slope_grav_mrad * 1e-3
    bias_rad = 0.0
    if scenario == "quadrature":
        random_slope = math.hypot(gravity_rad, wind_rad)
    elif scenario == "linear_correlated":
        random_slope = gravity_rad + wind_rad
    elif scenario == "systematic_bias":
        random_slope = gravity_rad
        bias_rad = 2.0 * wind_rad
    else:
        raise ValueError(f"Unknown error-combination scenario: {scenario}")
    total = sigma_total(
        eb["sigma_sun_mrad"] * 1e-3,
        random_slope,
        eb["sigma_spec_mrad"] * 1e-3,
        eb["sigma_track_mrad"] * 1e-3,
    )
    return intercept_factor(
        aperture_m,
        _focal_for_rim(aperture_m, rim_angle_deg),
        diameter_mm * 1e-3,
        total,
        track_bias_rad=bias_rad,
    )


def _static_table(base_cfg: dict, r1_cfg: dict) -> pd.DataFrame:
    central = r1_cfg["analysis"]["central"]
    rows = []
    for aperture_m, diameter_mm in itertools.product(
        _apertures(r1_cfg["analysis"]["aperture_grid"]),
        r1_cfg["analysis"]["receiver_diameters_mm"],
    ):
        rows.append({
            "aperture_m": aperture_m,
            "rim_angle_deg": 80.0,
            "focal_m": _focal_for_rim(aperture_m),
            "receiver_diameter_mm": diameter_mm,
            "gamma_static": _gamma(
                base_cfg, aperture_m, diameter_mm, 0.0, 0.0,
                central["c_w_rad_pa"], central["aperture_exponent"],
                central["sigma_slope_grav_mrad"],
            ),
        })
    return pd.DataFrame(rows)


def _joint_table(base_cfg: dict, r1_cfg: dict) -> pd.DataFrame:
    analysis = r1_cfg["analysis"]
    rows = []
    for wind_speed_ms, slope_grav_mrad, diameter_mm, c_w, aperture_exp in itertools.product(
        analysis["wind_speeds_ms"],
        analysis["sigma_slope_grav_mrad"],
        analysis["receiver_diameters_mm"],
        analysis["c_w_rad_pa"],
        analysis["aperture_exponents"],
    ):
        row = {
            "wind_speed_ms": wind_speed_ms,
            "sigma_slope_grav_mrad": slope_grav_mrad,
            "receiver_diameter_mm": diameter_mm,
            "c_w_rad_pa": c_w,
            "aperture_exponent": aperture_exp,
        }
        for scenario in ("quadrature", "linear_correlated", "systematic_bias"):
            sea = _gamma(
                base_cfg, 8.6, diameter_mm, 0.0, wind_speed_ms, c_w,
                aperture_exp, slope_grav_mrad, scenario,
            )
            golmud = _gamma(
                base_cfg, 8.6, diameter_mm, 2801.0, wind_speed_ms, c_w,
                aperture_exp, slope_grav_mrad, scenario,
            )
            delta = golmud - sea
            row[f"gamma_sea_{scenario}"] = sea
            row[f"gamma_golmud_{scenario}"] = golmud
            row[f"delta_gamma_{scenario}"] = delta
            row[f"relative_delta_percent_{scenario}"] = 100.0 * delta / sea
        rows.append(row)
    return pd.DataFrame(rows)


def _rim_table(base_cfg: dict, r1_cfg: dict) -> pd.DataFrame:
    central = r1_cfg["analysis"]["central"]
    rows = []
    for rim_deg in r1_cfg["analysis"]["rim_angles_deg"]:
        focal_m = _focal_for_rim(8.6, rim_deg)
        gamma = _gamma(
            base_cfg, 8.6, 80, 0.0, 0.0, central["c_w_rad_pa"],
            central["aperture_exponent"], central["sigma_slope_grav_mrad"],
            rim_angle_deg=rim_deg,
        )
        rows.append({"aperture_m": 8.6, "receiver_diameter_mm": 80,
                     "rim_angle_deg": rim_deg, "focal_m": focal_m,
                     "gamma_static": gamma})
    return pd.DataFrame(rows)


def _parameter_table(base_cfg: dict, r1_cfg: dict) -> pd.DataFrame:
    eb = base_cfg["optics"]["error_budget"]
    analysis = r1_cfg["analysis"]
    return pd.DataFrame([
        ("Aperture width", "W", "m", "5.77--8.60", "analysis matrix", "defined"),
        ("Receiver outer diameter", "D", "mm", "70, 80, 90", "analysis matrix", "defined"),
        ("Rim angle", "phi_r", "deg", "75, 80, 85", "analysis matrix", "defined"),
        ("Solar-shape RMS", "sigma_sun", "mrad", eb["sigma_sun_mrad"], "Gaussian approximation; Bendt method", "assumed approximation"),
        ("Static slope RMS", "sigma_grav", "mrad", "2.0, 2.5, 3.0", "adopted static scenario; no isolated gravity measurement", "assumed"),
        ("Specularity RMS", "sigma_spec", "mrad", eb["sigma_spec_mrad"], "model assumption", "assumed"),
        ("Random tracking RMS", "sigma_track", "mrad", eb["sigma_track_mrad"], "model assumption", "assumed"),
        ("Wind speed", "v", "m/s", "5, 10, 15", "controlled scenarios", "defined"),
        ("Elevation", "z", "m", "0, 2801", "controlled scenarios", "defined"),
        ("Wind-to-slope coefficient", "c_w", "rad/Pa", "1.0, 1.7, 2.5e-5", "scenario parameter; not measured", "assumed"),
        ("Aperture exponent", "a", "-", "1.0, 1.5, 2.0", "scenario parameter; not measured", "assumed"),
        ("Reference aperture", "W_ref", "m", base_cfg["wind"]["w_ref_m"], "normalization width", "defined"),
        ("Common temperature", "T", "K", 293.15, "fixed 20 C; not atmospheric lapse temperature", "defined"),
        ("Specific gas constant", "R_a", "J/(kg K)", 287.05, "dry-air ideal gas approximation", "model constant"),
        ("Pressure relation", "p(z)", "Pa", "101325*(1-2.25577e-5*z)^5.25588", "tropospheric standard-atmosphere approximation", "model relation"),
        ("Density sea/high", "rho", "kg/m3", "1.2041183164; 0.8544512227", "calculated at 293.15 K", "calculated"),
        ("Quadrature intervals", "n", "-", 400, "trapezoidal rule; 401 nodes", "numerical"),
        ("Aperture grid", "W_grid", "m", "30 equally spaced inclusive endpoints plus 7.5; 31 unique", "analysis configuration", "numerical"),
        ("Mirror/receiver/spill lengths", "L", "m", "150/152/152", "SolTrace geometry", "numerical validation"),
        ("Benchmark focal lengths", "f", "m", "1.71/2.23/2.56; rim cases recalculated", "validation case configuration", "numerical validation"),
        ("Ray hits and convergence hits", "N", "-", "500000; 1000000", "effective mirror hits", "numerical validation"),
        ("Seeds", "seed", "-", "26091,26092,26093,26094,26095", "five replicates; one thread", "reproducibility"),
        ("Acceptance tolerances", "convergence/closure/max residual/RMSE", "-", "0.0002/0.0001/0.002/0.001", "configured tolerances; not a global error bound", "numerical validation"),
        ("Mean sampling interval", "CI95", "-", "mean +/- 2.7764451052*sample_sd/sqrt(5)", "approximate Student-t interval; df=4", "numerical validation"),
        ("Runtime hashes", "SHA256", "-", "soltrace/runtime-metadata.json", "PySolTrace and coretrace hashes verified 2026-09-07", "reproducibility"),
    ], columns=["parameter", "symbol", "unit", "value_or_range", "source", "evidence_strength"])


def _industry_table() -> pd.DataFrame:
    return pd.DataFrame([
        ("CGN 8.6 m", 8.6, "NR", "NR", "non-peer-reviewed corporate news", "NR", "NR", "NR", "deployment only; accessible source has no intercept or receiver diameter"),
        ("Longteng RT86", 8.6, "UV", "UV", "non-peer-reviewed industry presentation", "UV", "UV", "UV", "deployment only; original detailed record unavailable for verification"),
    ], columns=["collector", "aperture_m", "receiver_diameter_mm", "reported_intercept",
                "source_type", "sample_size", "uncertainty", "test_wind_state", "use_in_this_study"])


def _fig_static(static: pd.DataFrame, outdir: str) -> str:
    _submission_style()
    fig, ax = plt.subplots(figsize=(6.8, 4.2))
    for diameter, marker, color in ((70, "o", "#4C78A8"), (80, "^", "#F28E2B"), (90, "s", "#59A14F")):
        data = static[static["receiver_diameter_mm"] == diameter]
        ax.plot(data["aperture_m"], data["gamma_static"], marker=marker,
                markevery=10, lw=1.7, color=color, label=f"{diameter} mm")
    ax.set(xlabel="Aperture width (m)", ylabel="Static intercept factor $\\gamma$",
           xlim=(5.70, 8.67), ylim=(0.925, 1.002))
    ax.grid(axis="y", alpha=0.25)
    ax.legend(title="Receiver OD", frameon=False, ncol=3, loc="lower left")
    return _save(fig, "Figure_01_gamma_vs_aperture.png", outdir, True)


def _fig_soltrace(runs: pd.DataFrame, summary: pd.DataFrame, outdir: str) -> str:
    _submission_style()
    fig, (ax, residual_ax) = plt.subplots(
        2, 1, figsize=(7.4, 5.7), sharex=True,
        gridspec_kw={"height_ratios": [3.1, 1.1], "hspace": 0.08},
    )
    x = np.arange(len(summary))
    yerr = summary["ci95_high"].to_numpy() - summary["gamma_soltrace_mean"].to_numpy()
    ax.plot(x, summary["gamma_analytical"], "o", ms=5, color="#1F4E79", label="Analytical")
    ax.errorbar(x, summary["gamma_soltrace_mean"], yerr=yerr, fmt="s", ms=4,
                color="#C44E52", capsize=2.5, lw=1, label="SolTrace mean and 95% CI")
    for index, case_id in enumerate(summary["case_id"]):
        replicate = runs[runs["case_id"] == case_id]
        ax.scatter(np.full(len(replicate), index) + np.linspace(-0.12, 0.12, len(replicate)),
                   replicate["gamma_soltrace"], s=9, color="#C44E52", alpha=0.35)
    residual = summary["residual_soltrace_minus_analytical"].to_numpy() * 1e3
    residual_ax.axhline(0, color="0.35", lw=0.8)
    residual_ax.axhline(2, color="0.65", lw=0.7, ls="--")
    residual_ax.axhline(-2, color="0.65", lw=0.7, ls="--")
    residual_ax.bar(x, residual, color=np.where(residual >= 0, "#4C78A8", "#F28E2B"), width=0.65)
    residual_ax.set_ylabel("Residual\n($10^{-3}$)")
    residual_ax.set_xlabel("Validation case")
    residual_ax.set_xticks(x)
    display_labels = [str(i + 1) for i in range(len(summary))]
    residual_ax.set_xticklabels(display_labels, fontsize=12)
    ax.set_ylabel("Intercept factor $\\gamma$")
    ax.grid(axis="y", alpha=0.22)
    residual_ax.grid(axis="y", alpha=0.18)
    ax.legend(frameon=False, ncol=2, loc="lower left")
    return _save(fig, "Figure_02_soltrace_validation.png", outdir, True)


def _fig_synergy(base_cfg: dict, r1_cfg: dict, outdir: str) -> str:
    _submission_style()
    analysis = r1_cfg["analysis"]
    central = analysis["central"]
    apertures = _apertures(analysis["aperture_grid"])
    fig, axes = plt.subplots(2, 3, figsize=(8.0, 5.8), sharex=True)
    colors = {5: "#4C78A8", 10: "#F28E2B", 15: "#C44E52"}
    for column, diameter in enumerate(analysis["receiver_diameters_mm"]):
        for wind_speed in analysis["wind_speeds_ms"]:
            sea = np.array([_gamma(base_cfg, w, diameter, 0, wind_speed,
                                    central["c_w_rad_pa"], central["aperture_exponent"],
                                    central["sigma_slope_grav_mrad"]) for w in apertures])
            high = np.array([_gamma(base_cfg, w, diameter, 2801, wind_speed,
                                     central["c_w_rad_pa"], central["aperture_exponent"],
                                     central["sigma_slope_grav_mrad"]) for w in apertures])
            delta = high - sea
            style = {5: "--", 10: "-", 15: "-."}[wind_speed]
            axes[0, column].plot(apertures, delta * 1e3, color=colors[wind_speed], lw=1.75, ls=style,
                                 label=f"{wind_speed} m/s")
            axes[1, column].plot(apertures, 100 * delta / sea, color=colors[wind_speed], lw=1.75, ls=style)
        band_abs = []
        band_rel = []
        for w in apertures:
            values = []
            relatives = []
            for c_w, exponent in itertools.product(analysis["c_w_rad_pa"], analysis["aperture_exponents"]):
                sea = _gamma(base_cfg, w, diameter, 0, 10, c_w, exponent,
                             central["sigma_slope_grav_mrad"])
                high = _gamma(base_cfg, w, diameter, 2801, 10, c_w, exponent,
                              central["sigma_slope_grav_mrad"])
                values.append(high - sea)
                relatives.append(100 * (high - sea) / sea)
            band_abs.append((min(values), max(values)))
            band_rel.append((min(relatives), max(relatives)))
        band_abs = np.asarray(band_abs)
        band_rel = np.asarray(band_rel)
        axes[0, column].fill_between(apertures, band_abs[:, 0] * 1e3,
                                     band_abs[:, 1] * 1e3, color="#F28E2B", alpha=0.16,
                                     label="10 m/s range" if column == 0 else None)
        axes[1, column].fill_between(apertures, band_rel[:, 0], band_rel[:, 1],
                                     color="#F28E2B", alpha=0.16)
        axes[0, column].text(0.95, 0.05, f"{diameter} mm", transform=axes[0, column].transAxes,
                             ha="right", va="bottom", fontweight="bold")
        axes[0, column].grid(axis="y", alpha=0.2)
        axes[1, column].grid(axis="y", alpha=0.2)
        axes[1, column].set_xlabel("Aperture width (m)")
    for row in range(2):
        for column in range(3):
            axes[row, column].text(
                0.04, 0.92, f"({chr(97 + row * 3 + column)})",
                transform=axes[row, column].transAxes, va="top",
            )
    axes[0, 0].set_ylabel("Absolute $\\Delta\\gamma$ ($10^{-3}$)")
    axes[1, 0].set_ylabel("Relative $\\Delta\\gamma/\\gamma_{sea}$ (%)")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, ncol=4, loc="upper center", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    # Preserve the reserved legend area; the shared _save would run tight_layout again.
    base = os.path.join(outdir, "Figure_03_altitude_wind_synergy")
    fig.savefig(base + ".png", dpi=200)
    fig.savefig(base + ".pdf")
    plt.close(fig)
    return base + ".png"


def _main_effect_ranges(joint: pd.DataFrame) -> pd.DataFrame:
    factors = ["wind_speed_ms", "sigma_slope_grav_mrad", "receiver_diameter_mm",
               "c_w_rad_pa", "aperture_exponent"]
    rows = []
    for factor in factors:
        grouped = joint.groupby(factor)["delta_gamma_quadrature"].mean().sort_index()
        rows.append({"factor": factor, "low_mean": grouped.iloc[0],
                     "high_mean": grouped.iloc[-1],
                     "main_effect_range": grouped.max() - grouped.min()})
    return pd.DataFrame(rows).sort_values("main_effect_range")


def _fig_tornado(joint: pd.DataFrame, outdir: str) -> str:
    _submission_style()
    effects = _main_effect_ranges(joint)
    labels = {
        "wind_speed_ms": "Wind speed $v$", "sigma_slope_grav_mrad": "Gravity slope RMS",
        "receiver_diameter_mm": "Receiver diameter $D$", "c_w_rad_pa": "$c_w$ scenario",
        "aperture_exponent": "Aperture exponent $a$",
    }
    fig, ax = plt.subplots(figsize=(6.7, 3.9))
    values = effects["main_effect_range"].to_numpy() * 1e3
    ax.barh([labels[value] for value in effects["factor"]], values, color="#4C78A8")
    for index, value in enumerate(values):
        ax.text(value, index, f" {value:.2f}", va="center", fontsize=11)
    ax.set_xlabel("Range of mean absolute altitude gain $\\Delta\\gamma$ ($10^{-3}$)")
    ax.set_xlim(0, values.max() * 1.09)
    ax.grid(axis="x", alpha=0.22)
    return _save(fig, "Figure_04_joint_sensitivity_tornado.png", outdir, True)


def run_paper_b_revision(analysis_config: str = "config/paper_b_r1.json",
                         soltrace_dir: str = "results/paper_b/soltrace",
                         outdir: str = "results/paper_b") -> dict:
    r1_cfg = _read_json(analysis_config)
    base_cfg = load_config(r1_cfg["base_config"])
    os.makedirs(outdir, exist_ok=True)
    static = _static_table(base_cfg, r1_cfg)
    joint = _joint_table(base_cfg, r1_cfg)
    rim = _rim_table(base_cfg, r1_cfg)
    static.to_csv(os.path.join(outdir, "Table_01_static_aperture.csv"), index=False)
    joint.to_csv(os.path.join(outdir, "Table_02_joint_scenario_sensitivity.csv"), index=False)
    rim.to_csv(os.path.join(outdir, "Table_04_rim_angle_sensitivity.csv"), index=False)
    _parameter_table(base_cfg, r1_cfg).to_csv(os.path.join(outdir, "Table_05_parameter_register.csv"), index=False)
    _industry_table().to_csv(os.path.join(outdir, "Table_06_industry_consistency.csv"), index=False)

    runs = pd.read_csv(os.path.join(soltrace_dir, "Table_03_soltrace_runs.csv"))
    soltrace = pd.read_csv(os.path.join(soltrace_dir, "Table_03_soltrace_validation.csv"))
    _fig_geometry_schematic(outdir, True, min_fontsize=12)
    _fig_static(static, outdir)
    _fig_soltrace(runs, soltrace, outdir)
    _fig_synergy(base_cfg, r1_cfg, outdir)
    _fig_tornado(joint, outdir)

    central = r1_cfg["analysis"]["central"]
    superlinearity = {}
    for diameter in r1_cfg["analysis"]["receiver_diameters_mm"]:
        deltas = {}
        for width in (5.77, 8.6):
            sea = _gamma(base_cfg, width, diameter, 0, central["wind_speed_ms"],
                         central["c_w_rad_pa"], central["aperture_exponent"],
                         central["sigma_slope_grav_mrad"])
            high = _gamma(base_cfg, width, diameter, 2801, central["wind_speed_ms"],
                          central["c_w_rad_pa"], central["aperture_exponent"],
                          central["sigma_slope_grav_mrad"])
            deltas[width] = high - sea
        superlinearity[str(diameter)] = (deltas[8.6] / deltas[5.77]) / (8.6 / 5.77)
    residual = soltrace["residual_soltrace_minus_analytical"].to_numpy(float)
    summary = {
        "joint_scenarios": int(len(joint)),
        "quadrature_delta_min": float(joint["delta_gamma_quadrature"].min()),
        "quadrature_delta_max": float(joint["delta_gamma_quadrature"].max()),
        "relative_delta_percent_min": float(joint["relative_delta_percent_quadrature"].min()),
        "relative_delta_percent_max": float(joint["relative_delta_percent_quadrature"].max()),
        "superlinearity_index": superlinearity,
        "soltrace_max_absolute_residual": float(np.max(np.abs(residual))),
        "soltrace_rmse": float(np.sqrt(np.mean(residual ** 2))),
        "main_effect_ranges": _main_effect_ranges(joint).to_dict(orient="records"),
    }
    with open(os.path.join(outdir, "analysis-summary.json"), "w", encoding="utf-8") as stream:
        json.dump(summary, stream, indent=2)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate Paper B R1 analysis package")
    parser.add_argument("--analysis-config", default="config/paper_b_r1.json")
    parser.add_argument("--soltrace-dir", default="results/paper_b/soltrace")
    parser.add_argument("--outdir", default="results/paper_b")
    args = parser.parse_args()
    print(json.dumps(run_paper_b_revision(args.analysis_config, args.soltrace_dir, args.outdir), indent=2))
