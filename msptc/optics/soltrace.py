"""PySolTrace adapter for independent parabolic-trough intercept validation.

The production model remains the analytical error-cone implementation. This
adapter builds a loss-free SolTrace trough whose only loss is ray spill from
the cylindrical receiver. PySolTrace is imported lazily so normal local runs
do not require a SolTrace installation.
"""
from dataclasses import dataclass
import importlib
import math
import os
import sys
import time

from msptc.optics.base import OpticalModel, FluxProfile


@dataclass(frozen=True)
class SolTraceRunResult:
    gamma_soltrace: float
    mirror_hits: int
    absorber_hits: int
    spill_hits: int
    closure_error: float
    seed: int
    num_ray_hits: int
    runtime_s: float


def _count_intercept(raydata) -> tuple[float, int, int, int, float]:
    """Return intercept and stage-count closure from a PySolTrace ray table."""
    mirror_hits = int((raydata["stage"] == 1).sum())
    # PySolTrace records every ray entering a trace-through stage. A negative
    # element id denotes absorption/termination on the stage element; element
    # zero denotes a miss that continues to the next stage.
    absorber_hits = int(((raydata["stage"] == 2)
                         & (raydata["element"] < 0)).sum())
    spill_hits = int(((raydata["stage"] == 3)
                      & (raydata["element"] < 0)).sum())
    if mirror_hits <= 0:
        raise RuntimeError("SolTrace returned no mirror-stage ray hits")
    gamma_absorber = absorber_hits / mirror_hits
    gamma_spill = 1.0 - spill_hits / mirror_hits
    closure_error = abs(gamma_absorber - gamma_spill)
    return gamma_absorber, mirror_hits, absorber_hits, spill_hits, closure_error


class SolTraceAdapter(OpticalModel):
    """Build and execute a pure-geometric parabolic-trough SolTrace model."""

    def __init__(self, collector_cfg: dict, receiver_cfg: dict,
                 soltrace_api_dir: str | None = None):
        self.aperture_m = float(collector_cfg["aperture_m"])
        self.focal_m = float(collector_cfg["focal_m"])
        self.sca_length_m = float(collector_cfg.get("sca_length_m", 150.0))
        self.d_abs_out_m = float(receiver_cfg["d_abs_out_m"])
        self.soltrace_api_dir = soltrace_api_dir or os.environ.get("SOLTRACE_API_DIR")
        self._model = None

    def _load_pysoltrace(self):
        if not self.soltrace_api_dir:
            raise RuntimeError(
                "PySolTrace runtime not configured; set SOLTRACE_API_DIR or pass "
                "soltrace_api_dir"
            )
        api_dir = os.path.abspath(os.path.expanduser(self.soltrace_api_dir))
        module_path = os.path.join(api_dir, "pysoltrace.py")
        if not os.path.isfile(module_path):
            raise RuntimeError(f"pysoltrace.py not found in {api_dir}")
        if api_dir not in sys.path:
            sys.path.insert(0, api_dir)
        return importlib.import_module("pysoltrace")

    def build_intercept_model(self, error_budget: dict,
                              slope_wind_mrad: float = 0.0,
                              rim_angle_deg: float | None = None,
                              total_mirror_slope_mrad: float | None = None,
                              spill_plane_width_m: float | None = None):
        """Build a loss-free trough using the manuscript optical-error budget."""
        pst = self._load_pysoltrace()
        model = pst.PySolTrace()

        focal_m = self.focal_m
        if rim_angle_deg is not None:
            focal_m = self.aperture_m / (
                4.0 * math.tan(math.radians(float(rim_angle_deg)) / 2.0)
            )

        optic_reflector = model.add_optic("Reflector")
        optic_reflector.front.reflectivity = 1.0
        optic_reflector.front.transmissivity = 0.0
        optic_reflector.front.dist_type = "g"
        slope_grav = float(error_budget["sigma_slope_grav_mrad"])
        if total_mirror_slope_mrad is None:
            optic_reflector.front.slope_error = math.hypot(
                slope_grav, float(slope_wind_mrad)
            )
        else:
            if not math.isfinite(total_mirror_slope_mrad) or total_mirror_slope_mrad < 0:
                raise ValueError("Total mirror slope must be finite and nonnegative")
            # Already includes static/wind covariance. Do not add wind twice.
            optic_reflector.front.slope_error = float(total_mirror_slope_mrad)
        optic_reflector.front.spec_error = float(error_budget["sigma_spec_mrad"])

        optic_absorber = model.add_optic("Absorber")
        optic_absorber.front.reflectivity = 0.0
        optic_absorber.front.transmissivity = 0.0
        optic_absorber.back.reflectivity = 0.0
        optic_absorber.back.transmissivity = 0.0

        sun = model.add_sun()
        sun.shape = "g"
        sun.sigma = math.hypot(
            float(error_budget["sigma_sun_mrad"]),
            float(error_budget["sigma_track_mrad"]),
        )
        sun.position = pst.Point(0.0, 0.0, 100.0)

        mirror_stage = model.add_stage()
        mirror = mirror_stage.add_element()
        mirror.optic = optic_reflector
        mirror.position = pst.Point(0.0, 0.0, -focal_m)
        mirror.aim = pst.Point(0.0, 0.0, 100.0)
        mirror.zrot = 0.0
        mirror.surface_parabolic(focal_m, float("inf"))
        mirror.aperture_singleax_curve(
            -self.aperture_m / 2.0,
            self.aperture_m / 2.0,
            self.sca_length_m,
        )

        receiver_stage = model.add_stage()
        receiver_stage.is_tracethrough = True
        receiver = receiver_stage.add_element()
        receiver.position = pst.Point(0.0, 0.0, -self.d_abs_out_m / 2.0)
        receiver.aim = pst.Point(0.0, 0.0, 100.0)
        receiver.zrot = 0.0
        receiver.optic = optic_absorber
        receiver.surface_cylindrical(self.d_abs_out_m / 2.0)
        receiver.aperture_singleax_curve(0.0, 0.0, self.sca_length_m + 2.0)

        spill_stage = model.add_stage()
        spill = spill_stage.add_element()
        spill.position = pst.Point(0.0, 0.0, 0.1)
        spill.aim = pst.Point(0.0, 0.0, 0.0)
        spill.optic = optic_absorber
        spill.surface_flat()
        spill_width = self.aperture_m if spill_plane_width_m is None else float(spill_plane_width_m)
        if not math.isfinite(spill_width) or spill_width < self.aperture_m:
            raise ValueError("Spill plane must be at least as wide as the mirror")
        spill.aperture_rectangle(spill_width, self.sca_length_m + 2.0)

        model.is_sunshape = True
        model.is_surface_errors = True
        self.focal_m = focal_m
        self._model = model
        return model

    def run_intercept(self, seed: int, num_ray_hits: int = 500_000,
                      nthread: int = 1) -> SolTraceRunResult:
        if self._model is None:
            raise RuntimeError("build_intercept_model must be called before run_intercept")
        if not 1 <= int(seed) <= 65535:
            raise ValueError("SolTrace seed must be in the 16-bit range 1..65535")
        if int(num_ray_hits) <= 0:
            raise ValueError("num_ray_hits must be positive")
        self._model.num_ray_hits = int(num_ray_hits)
        self._model.max_rays_traced = int(num_ray_hits) * 100
        started = time.perf_counter()
        status = self._model.run(seed=int(seed), as_power_tower=False,
                                 nthread=int(nthread))
        runtime_s = time.perf_counter() - started
        # coretrace returns the traced-ray count on successful runs, not a
        # boolean status code (the official PySolTrace examples ignore it).
        if status is None or int(status) < 0:
            raise RuntimeError(f"SolTrace failed with status {status}")
        gamma, mirror, absorber, spill, closure = _count_intercept(
            self._model.raydata
        )
        return SolTraceRunResult(
            gamma_soltrace=gamma,
            mirror_hits=mirror,
            absorber_hits=absorber,
            spill_hits=spill,
            closure_error=closure,
            seed=int(seed),
            num_ray_hits=int(num_ray_hits),
            runtime_s=runtime_s,
        )

    def write_input(self, path: str) -> str:
        if self._model is None:
            raise RuntimeError("build_intercept_model must be called before write_input")
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        self._model.write_soltrace_input_file(path)
        return path

    def build_deck(self) -> str:
        """Return a compact human-readable geometry summary."""
        return (
            "// SolTrace parabolic trough intercept model\n"
            f"// aperture width = {self.aperture_m} m\n"
            f"// focal length = {self.focal_m} m\n"
            f"// SCA length = {self.sca_length_m} m\n"
            f"// absorber OD = {self.d_abs_out_m} m\n"
            "// surface: parabolic; receiver: cylindrical\n"
        )

    def parse_results(self, path: str):
        raise NotImplementedError("Use run_intercept for manuscript validation runs")

    def efficiency(self, theta_deg: float) -> float:
        raise NotImplementedError(
            "The SolTrace adapter currently validates geometric intercept only"
        )

    def flux_on_absorber(self, theta_deg: float, dni: float) -> FluxProfile:
        raise NotImplementedError(
            "Flux-map extraction is outside the Paper B R1 validation scope"
        )
