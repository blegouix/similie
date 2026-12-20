# SPDX-FileCopyrightText: 2026 Baptiste Legouix
# SPDX-License-Identifier: AGPL-3.0-or-later
# AI-GENERATED
"""Run one performance suite or the separate HD reference-validation suite."""

import argparse
import hashlib
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import time
import xml.etree.ElementTree as ET
from dataclasses import dataclass, replace
from pathlib import Path

import h5py
import numpy as np
from post_process import process
from nsys_report import profile_command, summarize_profile


def basis_suite(basis, reference=False):
    order = {"constant": 1, "lagrange": 2, "splines": 3, "fourier": 1}[basis]
    return order, (64,) if reference and basis != "constant" else (64, 128)


PERFORMANCE_STEPS = 5
STRATEGY_RTOL = 1e-7
STRATEGY_ATOL = 1e-9
REFERENCE_HISTORY_TOLERANCE = 0.5
REFERENCE_ENERGY_TOLERANCE = 0.1
REFERENCE_SLICE_TOLERANCE = 1.5
COMPRESSIBLE_SLICE_TOLERANCE = 2.5
STRATEGIES = (
    (),
    ("--levi-civita-continuous-hodge-star",),
    (
        "--weighted-levi-civita-discrete-hodge-star",
        "--diagonal-reduction",
        "--levi-civita-continuous-hodge-star",
        "--diagonal-reconstruction",
    ),
    (
        "--staged-weighted-levi-civita-discrete-hodge-star",
        "--diagonal-reduction",
        "--levi-civita-continuous-hodge-star",
        "--diagonal-reconstruction",
    ),
    (
        "--staged-discrete-hodge-star",
        "--diagonal-reduction",
        "--levi-civita-continuous-hodge-star",
        "--diagonal-reconstruction",
    ),
    (
        "--staged-codifferential",
        "--weighted-levi-civita-discrete-hodge-star",
        "--diagonal-reduction",
        "--levi-civita-continuous-hodge-star",
        "--diagonal-reconstruction",
    ),
    (
        "--staged-laplacian",
        "--weighted-levi-civita-discrete-hodge-star",
        "--diagonal-reduction",
        "--levi-civita-continuous-hodge-star",
        "--diagonal-reconstruction",
    ),
)
# CI uses the default FEEC strategy. The standalone strategy suite also
# supports diagonal transfers.
FEEC_STRATEGIES = ((), ("--diagonal-reduction", "--diagonal-reconstruction"))
VARIANTS = tuple(
    (basis, formulation)
    for basis in ("constant", "lagrange", "splines", "fourier")
    for formulation in ("strong-formulation", "feec")
    if (basis, formulation) != ("constant", "feec")
)


@dataclass(frozen=True)
class Case:
    basis: str
    formulation: str
    n: int
    strategy: int
    reference: bool = False

    @property
    def order(self):
        return basis_suite(self.basis)[0]

    @property
    def variant(self):
        return f"{self.basis}-{self.order}-{self.formulation}"

    @property
    def flags(self):
        strategies = FEEC_STRATEGIES if self.formulation == "feec" else STRATEGIES
        return strategies[self.strategy]

    @property
    def label(self):
        return "+".join(self.flags) or "default"

    @property
    def nvtx(self):
        return f"TaylorGreen/N={self.n}/{self.variant}+{self.label}"

    @property
    def relative(self):
        subdir = "" if self.reference else f"strategy-{self.strategy + 1}/"
        return f"{self.variant}/{subdir}N{self.n}"

    def benchmark_name(self, configuration):
        suffix = "/iterations:1/repeats:1" if self.reference else ""
        return (
            f"TaylorGreen/{configuration}/N{self.n}/{self.variant}/{self.label}{suffix}"
        )


def suite_cases(reference=False):
    for basis, formulation in VARIANTS:
        feec = formulation == "feec"
        strategies = (
            (0 if feec else 3,)
            if reference or basis != "constant"
            else range(len(STRATEGIES))
        )
        for strategy in strategies:
            for n in basis_suite(basis, reference)[1]:
                yield Case(basis, formulation, n, strategy, reference)


REFERENCE_URL = "https://cfd.ku.edu/hiocfd/data.tgz"
REFERENCE_FILE = "spectral_Re1600_512.gdiag"
REFERENCE_SLICE = "wn_slice_x0_08000.out"
REFERENCE_CHECKSUMS = {
    REFERENCE_FILE: "8e01c0024ae2dde20df8dc77a20fa7fb41c3abef2fc528a2ac684afed96d6429",
    REFERENCE_SLICE: "a350f7627ecb6bd80caa03832d057227be43cbd0dbd67a7f85c8ffbbdbc094a4",
    "read_and_plot_w.py": "7d8112dfb171e71a5b9e9e05857466f31c5db6863ea6057aff42f0395714e557",
}


def execute(command, directory, environment=None, timeout=None, stream_output=True):
    """Preserve complete output in run.log, optionally streaming it to the console."""
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "command.json").write_text(
        json.dumps(list(map(str, command)), indent=2)
    )
    with (
        (directory / "run.log").open("w") as log,
        (directory / "run.log").open() as output,
    ):
        child = subprocess.Popen(
            list(map(str, command)),
            cwd=directory,
            env=environment,
            stdout=log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        started = time.monotonic()
        try:
            while True:
                if timeout is not None and time.monotonic() - started >= timeout:
                    raise subprocess.TimeoutExpired(child.args, timeout)
                try:
                    status = child.wait(timeout=1)
                except subprocess.TimeoutExpired:
                    status = None
                if stream_output:
                    sys.stdout.write(output.read())
                    sys.stdout.flush()
                if status is not None:
                    break
        finally:
            # A profiler can die while its injected application remains alive.
            # Monitor the profiler itself rather than waiting for pipe EOF,
            # and release its descendants on failure or cancellation.
            try:
                os.killpg(child.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            child.wait()
        if status:
            if not stream_output:
                sys.stdout.write((directory / "run.log").read_text())
                sys.stdout.flush()
            raise RuntimeError(
                f"Benchmark exited with status {status}; see {directory / 'run.log'}"
            )


def initial_energy(n, basis, order, formulation="strong-formulation"):
    # The initial potential is a product of first harmonics. Its face
    # projection has two integrated directions and velocity has one.
    a = np.pi / n
    c = np.cos(2 * a)
    projection = np.cos(a)
    # The potential contributes one edge/nodal ratio via the
    # codifferential. The energy pairing contributes edge * nodal**2,
    # leaving just the cube of the one-dimensional edge factor.
    edge = 1.0
    if basis == "fourier":
        projection = np.sinc(1 / n)
        edge = 1 / projection ** (2 if formulation == "feec" else 1)
    elif basis == "lagrange" and order == 2:
        projection *= (7 - c) / 6
        if formulation == "feec":
            edge = (7 - c) / 6
    elif basis == "splines" and order == 3:
        projection *= (5 + c) / (2 * (2 + c))
        if formulation == "feec":
            edge = (66 + 52 * c + 2 * np.cos(4 * a)) / (120 * ((2 + c) / 3) ** 2)
        else:
            edge = 0.75 * (3 + c) / (2 + c)
    amplitude = np.sinc(1 / n) * projection**2
    return 0.125 * amplitude**2 * edge**3


def validate_trajectory(path, configuration, n, reference=False):
    record = json.loads(path.read_text())
    if record["configuration"] != configuration or record["N"] != n:
        raise ValueError(f"Wrong configuration or resolution: {path}")
    if record["mode"] != ("reference" if reference else "performance"):
        raise ValueError(f"Wrong trajectory mode: {path}")
    if record["steps"] <= 0 or (not reference and record["steps"] != PERFORMANCE_STEPS):
        raise ValueError(f"Incorrect step count: {path}")
    monitoring_enabled = record.get("monitoring_enabled", True)
    if reference and not monitoring_enabled:
        raise ValueError(f"Reference validation requires monitoring: {path}")
    for key in (
        "solver_seconds",
        "mean_step_seconds",
        "cell_updates_per_second",
        "final_time",
    ):
        if not np.isfinite(record[key]) or record[key] <= 0:
            raise ValueError(f"Invalid {key}: {path}")
    hdf = path.with_name(path.name.removesuffix(".performance.json") + ".h5")
    with h5py.File(hdf, "r") as data:
        # Compressible states contain density, three momentum components, and
        # total energy. Incompressible states contain only the three velocity
        # components.
        components = 5 if configuration.startswith("compressible") else 3
        state = data["final_state"][:]
        if state.shape != (components, n**3) or not np.all(np.isfinite(state)):
            raise ValueError(f"Invalid final state: {hdf}")
        if "final_electromagnetic_state" in data and not np.all(
            np.isfinite(data["final_electromagnetic_state"][:])
        ):
            raise ValueError(f"Invalid final electromagnetic state: {hdf}")
        if monitoring_enabled:
            monitors = data["monitors"][:]
            if monitors.shape != (record["steps"] + 1, 14) or not np.all(
                np.isfinite(monitors)
            ):
                raise ValueError(f"Invalid monitor history: {hdf}")
            if monitors[0, 0] != 0 or np.any(np.diff(monitors[:, 0]) <= 0):
                raise ValueError(f"Time did not advance monotonically: {hdf}")
            if monitors[-1, 0] != record["final_time"] or np.any(
                monitors[:, 11:13] <= 0
            ):
                raise ValueError(f"Invalid final time, density, or pressure: {hdf}")
            expected_energy = (
                initial_energy(
                    n,
                    record.get("basis", "constant"),
                    record.get("order", 1),
                    record.get("formulation", "strong-formulation"),
                )
                if configuration.startswith("incompressible")
                else 0.125
            )
            if abs(monitors[0, 1] - expected_energy) > 1e-10:
                raise ValueError(
                    f"Incorrect initial Taylor-Green kinetic energy: {hdf}"
                )
            if np.max(np.abs(monitors[:, 8] - monitors[0, 8])) > 1e-8:
                raise ValueError(f"Mass conservation exceeded tolerance: {hdf}")
            if (
                configuration.startswith("incompressible")
                and np.max(monitors[:, 10]) > 1e-8
            ):
                raise ValueError(
                    f"Incompressibility constraint exceeded tolerance: {hdf}"
                )
            constraints = data["reconstruction_monitors"][:]
            if (
                not np.all(np.isfinite(constraints))
                or np.max(constraints[:, 1:]) > 1e-8
            ):
                raise ValueError(f"Reconstruction constraint exceeded tolerance: {hdf}")
            if "electromagnetic_monitors" in data:
                electromagnetic = data["electromagnetic_monitors"][:]
                if not np.all(np.isfinite(electromagnetic)):
                    raise ValueError(f"Nonfinite electromagnetic monitors: {hdf}")
                if np.max(electromagnetic[:, 5:7]) > 1e-8:
                    raise ValueError(
                        f"Gauss or magnetic divergence constraint exceeded tolerance: {hdf}"
                    )
                if np.max(np.abs(electromagnetic[:, 8])) > 1e-8:
                    raise ValueError(f"Inconsistent field/fluid energy exchange: {hdf}")
        if reference:
            expected_times = np.sort(np.append(np.arange(0, 10, 0.033), [8, 10]))
            times = sorted(
                float(data[name]["time"][0])
                for name in data
                if name.startswith("snapshot_")
            )
            if (
                record["final_time"] != 10
                or len(times) != len(expected_times)
                or not np.allclose(times, expected_times, rtol=0, atol=1e-12)
            ):
                raise ValueError(
                    f"Reference must finish at t=10 with snapshots every 0.033 s, including t=8: {hdf}"
                )
            xmf = hdf.with_suffix(".xmf")
            try:
                grids = ET.parse(xmf).getroot().findall("./Domain/Grid/Grid")
            except (ET.ParseError, OSError) as error:
                raise ValueError(
                    f"Missing or invalid XDMF time series: {xmf}"
                ) from error
            times = [float(grid.find("Time").attrib["Value"]) for grid in grids]
            if len(times) != len(expected_times) or not np.allclose(
                times, expected_times, rtol=0, atol=1e-12
            ):
                raise ValueError(f"XDMF time series is incomplete: {xmf}")
    return record, hdf


def compare_strategies(
    baseline, candidate, baseline_record=None, candidate_record=None
):
    """Compare final states and, when collected, evolving monitors.

    All cases advance exactly five steps from the same initial state. Compare
    times as well as fields when trajectory records are supplied.
    Timing columns and Krylov residuals are deliberately excluded from equality.
    """
    results = {}
    with h5py.File(baseline, "r") as expected, h5py.File(candidate, "r") as actual:
        names = ["final_state"]
        if "monitors" in expected and "monitors" in actual:
            names.append("monitors")
        if "final_electromagnetic_state" in expected:
            names.append("final_electromagnetic_state")
        if ("monitors" in expected) != ("monitors" in actual):
            raise ValueError(f"Monitoring datasets differ: {candidate}")
        if (
            "electromagnetic_monitors" in expected
            and "electromagnetic_monitors" in actual
        ):
            names.append("electromagnetic_monitors")
        if ("electromagnetic_monitors" in expected) != (
            "electromagnetic_monitors" in actual
        ):
            raise ValueError(f"Electromagnetic monitoring datasets differ: {candidate}")
        for name in names:
            left, right = expected[name][:], actual[name][:]
            if name == "monitors":
                left, right = left[:, :13], right[:, :13]
            if left.shape != right.shape or not np.all(np.isfinite(right)):
                raise ValueError(
                    f"Invalid strategy comparison dataset {name}: {candidate}"
                )
            difference = np.abs(left - right)
            results[name] = {
                "max_absolute_error": float(np.max(difference)),
                "relative_l2_error": float(
                    np.linalg.norm(difference.ravel())
                    / max(np.linalg.norm(left.ravel()), STRATEGY_ATOL)
                ),
                "passed": bool(
                    np.all(difference <= STRATEGY_ATOL + STRATEGY_RTOL * np.abs(left))
                ),
            }
    if baseline_record is not None and candidate_record is not None:
        difference = abs(baseline_record["final_time"] - candidate_record["final_time"])
        results["final_time"] = {
            "max_absolute_error": difference,
            "relative_l2_error": difference
            / max(abs(baseline_record["final_time"]), STRATEGY_ATOL),
            "passed": difference
            <= STRATEGY_ATOL + STRATEGY_RTOL * abs(baseline_record["final_time"]),
        }
    return results


def reference_history(directory):
    """Use the checked-in workshop inputs and keep their provenance in artifacts."""
    directory.mkdir(parents=True, exist_ok=True)
    source = Path(__file__).parent / "reference_data"
    for name, expected in REFERENCE_CHECKSUMS.items():
        path = source / name
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError(f"Workshop reference checksum mismatch: {name}")
        shutil.copyfile(path, directory / name)
    (directory / "source.json").write_text(
        json.dumps(
            {
                "url": REFERENCE_URL,
                "description": "UCL dealiased pseudo-spectral 512^3 reference, HiOCFD C3.5 (previous edition of HOW4 BS1)",
                "sha256": REFERENCE_CHECKSUMS,
                "columns": [
                    "time",
                    "kinetic_energy",
                    "positive_dissipation",
                    "enstrophy",
                ],
                "vorticity_slice": {
                    "file": REFERENCE_SLICE,
                    "time": 8,
                    "plane": "x/L=-pi",
                    "shape": [512, 512],
                    "dtype": "little-endian float64",
                    "storage_axes": ["y", "z"],
                    "grid": "-pi + 2*pi*i/512, i=0,...,511; periodic endpoint excluded",
                    "quantity": "vorticity norm * L/V0",
                },
            },
            indent=2,
        )
        + "\n"
    )
    history = np.loadtxt(directory / REFERENCE_FILE)
    if (
        history.ndim != 2
        or history.shape[1] != 4
        or not np.all(np.isfinite(history))
        or history[0, 0] != 0
        or history[-1, 0] < 10
        or np.any(np.diff(history[:, 0]) <= 0)
    ):
        raise ValueError("Invalid workshop reference history")
    return history


def text_plot(
    time, simulation, reference, title, x_label="t", reference_label="UCL512"
):
    """A text plot works directly in GitHub logs; PNGs accompany the artifact."""
    width, height = 60, 10
    sample_time = np.linspace(time[0], time[-1], width)
    values = [
        np.interp(sample_time, time, series) for series in (simulation, reference)
    ]
    low, high = min(v.min() for v in values), max(v.max() for v in values)
    grid = [[" " for _ in range(width)] for _ in range(height)]
    for symbol, series in zip(("S", "R"), values, strict=True):
        rows = np.rint((high - series) / max(high - low, 1e-30) * (height - 1)).astype(
            int
        )
        for column, row in enumerate(rows):
            grid[row][column] = "+" if grid[row][column] != " " else symbol
    print(f"{title}: S=SimiLie R={reference_label} +=overlap")
    for row in grid:
        print("|" + "".join(row) + "|")
    print(f"{x_label}={time[0]:g}" + " " * 42 + f"{x_label}={time[-1]:g}")


def compare_reference(
    hdf, reference, tolerance=None, energy_tolerance=REFERENCE_ENERGY_TOLERANCE
):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    with h5py.File(hdf, "r") as data:
        monitors = data["monitors"][:]
    sample = reference[(reference[:, 0] >= 0) & (reference[:, 0] <= monitors[-1, 0])]
    metrics = {}
    figure, axes = plt.subplots(1, 3, figsize=(14, 4), constrained_layout=True)
    for axis, (name, column, ref_column) in zip(
        axes,
        (("kinetic_energy", 1, 1), ("dissipation", 3, 2), ("enstrophy", 4, 3)),
        strict=True,
    ):
        simulation = np.interp(sample[:, 0], monitors[:, 0], monitors[:, column])
        expected = sample[:, ref_column]
        error = float(np.linalg.norm(simulation - expected) / np.linalg.norm(expected))
        metrics[name] = {
            "relative_l2_error": error,
            "max_absolute_error": float(np.max(np.abs(simulation - expected))),
        }
        metric_tolerance = tolerance
        if name == "kinetic_energy" and tolerance is not None:
            metric_tolerance = min(tolerance, energy_tolerance)
        if metric_tolerance is not None:
            metrics[name]["passed"] = error <= metric_tolerance
        print(
            f"Reference comparison {hdf.stem}: {name} relative_L2_error={error:.6g}"
            + (
                f" tolerance={metric_tolerance:g} {'PASS' if error <= metric_tolerance else 'FAIL'}"
                if tolerance is not None
                else " (resolution-study metric)"
            )
        )
        axis.plot(sample[:, 0], expected, label="UCL spectral 512³")
        axis.plot(monitors[:, 0], monitors[:, column], label="SimiLie")
        axis.set(xlabel="t/tc", ylabel=name)
        axis.legend()
        text_plot(sample[:, 0], simulation, expected, name)
    figure.savefig(hdf.with_suffix(".reference-comparison.png"), dpi=160)
    plt.close(figure)
    hdf.with_suffix(".reference-comparison.json").write_text(
        json.dumps(metrics, indent=2) + "\n"
    )
    return metrics


class ReferenceValidationError(ValueError):
    """Reference metrics failed the configured accuracy checks."""


def validate_reference_comparisons(
    comparisons,
    history_tolerance=REFERENCE_HISTORY_TOLERANCE,
    slice_tolerance=REFERENCE_SLICE_TOLERANCE,
    energy_tolerance=REFERENCE_ENERGY_TOLERANCE,
    sizes=(64, 128),
):
    """Require bounded reference errors and improving HD history resolution.

    The limits are regression guards for these under-resolved grids, not DNS
    accuracy claims.
    A small absolute floor allows reference/model differences near convergence.
    """
    for tolerance in (history_tolerance, slice_tolerance, energy_tolerance):
        if not np.isfinite(tolerance) or tolerance <= 0:
            raise ValueError("Reference tolerances must be finite and positive")
    observables = ("kinetic_energy", "dissipation", "enstrophy", "vorticity_norm_t8")
    if set(comparisons) != {f"N{n}" for n in sizes}:
        raise ValueError("Missing reference comparison resolution")
    failures = []
    for n in sizes:
        metrics = comparisons[f"N{n}"]
        if set(metrics) != set(observables):
            raise ValueError(f"Incomplete reference comparisons at N={n}")
        for name in observables:
            metric = metrics[name]
            error = metric["relative_l2_error"]
            limit = (
                slice_tolerance if name == "vorticity_norm_t8" else history_tolerance
            )
            if name == "kinetic_energy":
                limit = min(energy_tolerance, history_tolerance)
            metric["passed"] = bool(
                np.isfinite(error)
                and 0 <= error < limit
                and np.isfinite(metric["max_absolute_error"])
                and metric["max_absolute_error"] >= 0
            )
            if not metric["passed"]:
                failures.append(
                    f"N={n} {name}: relative L2 error {error:g}, limit {limit:g}"
                )
    for name in observables[:3] if len(sizes) == 2 else ():
        coarse = comparisons[f"N{sizes[0]}"][name]["relative_l2_error"]
        fine = comparisons[f"N{sizes[1]}"][name]["relative_l2_error"]
        if fine > max(1.1 * coarse, 0.005):
            failures.append(
                f"{name}: reference error worsens with refinement ({coarse:g} -> {fine:g})"
            )
    if failures:
        raise ReferenceValidationError(
            "HD reference validation failed: " + "; ".join(failures)
        )


def compare_vorticity_slice(hdf, reference_directory, tolerance=None):
    """Compare pointwise norms at common nodes, retaining the historical cell-average diagnostic."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    reference = np.fromfile(reference_directory / REFERENCE_SLICE, dtype="<f8")
    if (
        reference.size != 512 * 512
        or not np.all(np.isfinite(reference))
        or np.any(reference < 0)
    ):
        raise ValueError("Invalid workshop vorticity slice")
    # The supplied reader loops over its first coordinate outside its second.
    # These are y and z on the x=-pi face; z is contiguous in the binary file.
    reference = reference.reshape(512, 512)
    with h5py.File(hdf, "r") as data:
        snapshots = [
            data[name]
            for name in data
            if name.startswith("snapshot_")
            and np.isclose(float(data[name]["time"][0]), 8, rtol=0, atol=1e-12)
        ]
        if len(snapshots) != 1:
            raise ValueError(
                "Expected exactly one t=8 snapshot for vorticity comparison"
            )
        field = snapshots[0]["vorticity"]
        simulation = np.linalg.norm(field[0], axis=-1)
        position = data["position"][0]
        # C3.5 specifies the periodic face. Also check the plane suggested
        # by the x0 filename, without choosing a plane from the measured error.
        # Taylor–Green is invariant under (x,y) -> (x+pi,y+pi), so confusing
        # these planes puts structures half a period apart in y.
        center = None
        n = simulation.shape[0]
        if n % 2 == 0 and field.shape == (n, n, n, 3):
            midpoint = data["position"][n // 2]
            if not np.allclose(midpoint[..., 0], 0, atol=1e-12) or not np.allclose(
                midpoint[..., 1:], position[..., 1:], rtol=0, atol=1e-12
            ):
                raise ValueError("Invalid x/L=0 vorticity plane coordinates")
            center = np.linalg.norm(field[n // 2], axis=-1)
            if not np.isfinite(center).all():
                raise ValueError("Nonfinite x/L=0 vorticity")
    coordinates = -np.pi + np.arange(n) * (2 * np.pi / n)
    if (
        simulation.shape != (n, n)
        or not np.all(np.isfinite(simulation))
        or n > 512
        or 512 % n
        or position.shape != (n, n, 3)
        or not np.allclose(position[..., 0], -np.pi, rtol=0, atol=1e-12)
        or not np.allclose(position[..., 1], coordinates[:, None], rtol=0, atol=1e-12)
        or not np.allclose(position[..., 2], coordinates[None, :], rtol=0, atol=1e-12)
    ):
        raise ValueError(
            "Vorticity comparison requires a matching periodic grid dividing 512"
        )
    # Average over a coarse cell centered on each matching node, with periodic
    # wrapping. Integrate the piecewise bilinear reference interpolant: for
    # even ratios, boundary nodes have half weight on either side. A forward
    # block average would shift the filter center away from the simulation node.
    stride = 512 // n
    filtered = reference
    for axis in (0, 1):
        averaged = np.zeros_like(filtered)
        for offset in range(-(stride // 2), stride // 2 + 1):
            weight = min(0.5, stride / 2 - offset) - max(-0.5, -stride / 2 - offset)
            averaged += weight * np.roll(filtered, offset, axis=axis)
        filtered = averaged / stride
    cell_average = filtered[::stride, ::stride]
    # The workshop reader and the exported vertex fields both sample
    # [-pi, pi) at integer grid indices. Match those coordinates exactly.
    expected = reference[::stride, ::stride]
    difference = simulation - expected
    metrics = {
        "source": REFERENCE_URL,
        "file": REFERENCE_SLICE,
        "time": 8,
        "plane": "x/L=-pi",
        "reference_sampling": "coincident periodic nodes",
        "cell_average_relative_l2_error": float(
            np.linalg.norm(simulation - cell_average) / np.linalg.norm(cell_average)
        ),
        "cell_average_max_absolute_error": float(
            np.max(np.abs(simulation - cell_average))
        ),
        "reference_filter": {
            "method": "periodic centered cell average (piecewise bilinear reference)",
            "width": float(2 * np.pi / n),
            "center": "simulation node",
            "reference_grid_stride": stride,
            "quantity": "vorticity norm",
        },
        "samples": int(simulation.size),
        "relative_l2_error": float(
            np.linalg.norm(difference) / np.linalg.norm(expected)
        ),
        "max_absolute_error": float(np.max(np.abs(difference))),
        "rms_absolute_error": float(np.sqrt(np.mean(difference**2))),
    }
    if center is not None:
        metrics["center_plane"] = {
            "plane": "x/L=0",
            "relative_l2_error": float(
                np.linalg.norm(center - expected) / np.linalg.norm(expected)
            ),
            "max_absolute_error": float(np.max(np.abs(center - expected))),
        }
    if tolerance is not None:
        metrics["passed"] = metrics["relative_l2_error"] < tolerance
    np.savetxt(
        hdf.with_suffix(".vorticity-comparison.csv"),
        np.column_stack(
            (
                position[..., 1].ravel(),
                position[..., 2].ravel(),
                simulation.ravel(),
                expected.ravel(),
                difference.ravel(),
                cell_average.ravel(),
                *([center.ravel()] if center is not None else []),
            )
        ),
        delimiter=",",
        header="y,z,simulation_vorticity_norm,reference_vorticity_norm,error,filtered_reference_vorticity_norm"
        + (",center_plane_vorticity_norm" if center is not None else ""),
        comments="",
    )
    hdf.with_suffix(".vorticity-comparison.json").write_text(
        json.dumps(metrics, indent=2) + "\n"
    )
    figure, axes = plt.subplots(1, 3, figsize=(15, 4), constrained_layout=True)
    maximum = max(float(expected.max()), float(simulation.max()))
    for axis, grid, norm, label in (
        (axes[0], coordinates, expected, f"UCL 512³, sampled at N={n}"),
        (axes[1], coordinates, simulation, f"SimiLie N={n}"),
    ):
        image = axis.pcolormesh(
            grid, grid, norm.T, shading="auto", vmin=0, vmax=maximum
        )
        levels = [
            level for level in (1, 5, 10, 20, 30) if norm.min() < level < norm.max()
        ]
        if levels:
            axis.contour(
                grid, grid, norm.T, levels=levels, colors="black", linewidths=0.4
            )
        axis.set(title=label, xlabel="y/L", ylabel="z/L", aspect="equal")
    figure.colorbar(image, ax=axes[:2], label="Vorticity norm * L/V0")
    bound = max(metrics["max_absolute_error"], 1e-15)
    image = axes[2].pcolormesh(
        coordinates,
        coordinates,
        difference.T,
        shading="auto",
        cmap="coolwarm",
        vmin=-bound,
        vmax=bound,
    )
    axes[2].set(
        title="SimiLie minus reference", xlabel="y/L", ylabel="z/L", aspect="equal"
    )
    figure.colorbar(image, ax=axes[2], label="Vorticity norm error")
    figure.suptitle("Taylor–Green: x/L=-pi, t/tc=8")
    figure.savefig(hdf.with_suffix(".vorticity-comparison.png"), dpi=160)
    plt.close(figure)
    print(
        f"Vorticity slice comparison {hdf.stem}: relative_L2_error={metrics['relative_l2_error']:.6g}, historical_cell_average_L2_error={metrics['cell_average_relative_l2_error']:.6g}, max_absolute_error={metrics['max_absolute_error']:.6g}"
    )
    return metrics


def write_report(output, phase, entries, error=None):
    lines = []
    if phase == "performance":
        lines.append(f"# Taylor–Green {phase}")
        lines.extend(
            (
                "",
                f"For the constant basis, final fluid/field states and final times are compared with the default strategy using rtol={STRATEGY_RTOL:g}, atol={STRATEGY_ATOL:g}. Other bases use the validation strategy for each formulation.",
            )
        )
        comparison_path = output / "strategy-comparison.json"
        if comparison_path.is_file():
            comparison_data = json.loads(comparison_path.read_text())
            comparisons = comparison_data["comparisons"]
            lines.extend(
                (
                    "",
                    f"Overall strategy equivalence: {'PASS' if comparison_data['passed'] else 'FAIL'}.",
                )
            )
            lines.extend(
                (
                    "| Basis and formulation | N | Strategy | Dataset | Max absolute error | Relative L2 error | Result |",
                    "| --- | ---: | ---: | --- | ---: | ---: | --- |",
                )
            )
            for case, datasets in comparisons.items():
                variant, strategy_name, _ = case.split("/")
                strategy = int(strategy_name.split("-")[-1])
                n = int(case.rsplit("N", 1)[-1])
                for name, metric in datasets.items():
                    lines.append(
                        f"| {variant} | {n} | {strategy} | {name} | {metric['max_absolute_error']:.6e} | {metric['relative_l2_error']:.6e} | {'PASS' if metric['passed'] else 'FAIL'} |"
                    )
    if phase == "validation":
        timed = [entry for entry in entries if "wall_seconds" in entry]
        if timed:
            lines.extend(
                (
                    "### Trajectory timings",
                    "",
                    "Wall time includes setup and all snapshots. Monitoring evaluates the first Runge–Kutta stage reused by the next step.",
                    "",
                    "| Basis | Formulation | N | Steps | Solver (s) | Monitoring (s) | Export (s) | Wall (s) |",
                    "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
                )
            )
            for entry in timed:
                lines.append(
                    f"| {entry['basis']} {entry['order']} | {entry['formulation']} | {entry['N']} | {entry['steps']} | "
                    f"{entry['solver_seconds']:.2f} | {entry['monitor_seconds']:.2f} | {entry['export_seconds']:.2f} | {entry['wall_seconds']:.2f} |"
                )
            lines.append("")
        gate_path = output / "reference-validation.json"
        if gate_path.exists():
            gate = json.loads(gate_path.read_text())
            lines.extend(
                (
                    f"Thresholds ({gate['fluid']}): kinetic energy <{min(gate['energy_relative_tolerance'], gate['history_relative_tolerance']):.0%}; "
                    f"dissipation/enstrophy <{gate['history_relative_tolerance']:.0%}; "
                    f"vorticity slice <{gate['slice_relative_tolerance']:.0%}.",
                    "",
                )
            )
        lines.extend(
            (
                "",
                "| Basis and formulation | N | Reference observable | Relative L2 error | Max absolute error |",
                "| --- | ---: | --- | ---: | ---: |",
            )
        )
        for path in sorted(output.glob("*/N*/*.reference-comparison.json")):
            for name, metric in json.loads(path.read_text()).items():
                lines.append(
                    f"| {path.parent.parent.name} | {path.parent.name[1:]} | {name} | {metric['relative_l2_error']:.3%} | {metric['max_absolute_error']:.6g} |"
                )
        for path in sorted(output.glob("*/N*/*.vorticity-comparison.json")):
            metric = json.loads(path.read_text())
            lines.append(
                f"| {path.parent.parent.name} | {path.parent.name[1:]} | nodal vorticity norm at t=8, x/L=-pi | {metric['relative_l2_error']:.3%} | {metric['max_absolute_error']:.6g} |"
            )
            if "center_plane" in metric:
                center = metric["center_plane"]
                lines.append(
                    f"| {path.parent.parent.name} | {path.parent.name[1:]} | nodal vorticity norm at t=8, x/L=0 (diagnostic only) | {center['relative_l2_error']:.3%} | {center['max_absolute_error']:.6g} |"
                )
            if "cell_average_relative_l2_error" in metric:
                lines.append(
                    f"| {path.parent.parent.name} | {path.parent.name[1:]} | vorticity vs cell-averaged reference (historical, diagnostic only) | {metric['cell_average_relative_l2_error']:.3%} | {metric['cell_average_max_absolute_error']:.6g} |"
                )
    if error:
        lines.extend(("", f"**FAILED:** {error}"))
    (output / "report.md").write_text("\n".join(lines) + "\n")
    (output / "manifest.json").write_text(
        json.dumps({"phase": phase, "runs": entries, "error": error}, indent=2) + "\n"
    )


def profile_performance(command, directory, configuration):
    """Bound CUPTI resource use by releasing the profiler after each case.

    Long suite captures can lose GPU timestamps while retaining NVTX ranges.
    Validate each independent timeline before publishing the combined timings.
    """
    timings = {"cases": {}}
    benchmark = None
    rows = []
    header_printed = False
    pending_profiles = []
    for spec in suite_cases():
        name = spec.benchmark_name(configuration)
        case = spec.nvtx
        capture = directory / "nsys" / spec.relative
        # Google Benchmark uses POSIX extended regex: \- is invalid
        # outside brackets, while Python re.escape also escapes hyphens.
        pattern = re.escape(name).replace(r"\-", "-")
        profiled, environment = profile_command(
            [
                *command,
                "--benchmark_color=true",
                f"--benchmark_filter=^{pattern}(/|$)",
            ],
            capture,
        )
        execute(profiled, capture, environment, stream_output=False)
        for line in (capture / "run.log").read_text().splitlines():
            plain_line = re.sub(r"\x1b\[[0-9;]*m", "", line)
            if plain_line.startswith("Benchmark ") and not header_printed:
                print(line)
                print("-" * len(plain_line))
                header_printed = True
            elif plain_line.startswith("TaylorGreen/"):
                print(line, flush=True)
        current = json.loads((directory / "benchmark.json").read_text())
        if benchmark is None:
            benchmark = current
        rows.extend(current["benchmarks"])
        pending_profiles.append((capture, case))
    for capture, case in pending_profiles:
        print(f"Summarizing Nsight Systems timeline: {case}", flush=True)
        timings["cases"].update(
            summarize_profile(capture, {case: PERFORMANCE_STEPS})["cases"]
        )
    benchmark["benchmarks"] = rows
    (directory / "benchmark.json").write_text(json.dumps(benchmark, indent=2) + "\n")
    (directory / "nsys/timings.json").write_text(json.dumps(timings, indent=2) + "\n")


def campaign(
    binary,
    output,
    fluid,
    transport,
    coupling,
    phase="performance",
    reference_relative_tolerance=None,
    reference_slice_relative_tolerance=None,
    reference_energy_relative_tolerance=REFERENCE_ENERGY_TOLERANCE,
):
    if phase == "validation" and coupling != "hd":
        raise ValueError("The long workshop validation is only defined for HD")
    if reference_relative_tolerance is None:
        reference_relative_tolerance = REFERENCE_HISTORY_TOLERANCE
    if reference_slice_relative_tolerance is None:
        reference_slice_relative_tolerance = (
            COMPRESSIBLE_SLICE_TOLERANCE
            if fluid == "compressible"
            else REFERENCE_SLICE_TOLERANCE
        )
    directory = output / phase
    directory.mkdir(parents=True, exist_ok=True)
    entries = []
    configuration = f"{fluid}_{transport}_{coupling}"
    command = [
        binary,
        f"--{fluid}",
        f"--{transport}",
        f"--{coupling}",
        "--ci-suite",
        f"--output-dir={directory}",
        f"--benchmark_out={directory / 'benchmark.json'}",
        "--benchmark_out_format=json",
    ]
    if phase == "performance":
        command += [
            "--no-snapshots",
            f"--benchmark_min_time={PERFORMANCE_STEPS}x",
            "--benchmark_repetitions=1",
        ]
    else:
        command += ["--reference-suite"]
        print(
            f"Validation thresholds ({fluid}): kinetic energy <"
            f"{min(reference_energy_relative_tolerance, reference_relative_tolerance):.0%}; "
            f"dissipation/enstrophy <{reference_relative_tolerance:.0%}; "
            f"vorticity slice <{reference_slice_relative_tolerance:.0%}.",
            flush=True,
        )
    try:
        if phase == "validation":
            reference = reference_history(directory / "reference-data")
        if phase == "performance":
            profile_performance(command, directory, configuration)
        else:
            execute(command, directory)
        benchmark = json.loads((directory / "benchmark.json").read_text())
        rows = [
            row
            for row in benchmark["benchmarks"]
            if row.get("run_type", "iteration") == "iteration"
        ]
        expected_names = {
            spec.benchmark_name(configuration): spec
            for spec in suite_cases(phase == "validation")
        }
        if len(rows) != len(expected_names) or any(
            row.get("error_occurred") or row.get("skipped") for row in rows
        ):
            raise ValueError("Incomplete Google Benchmark suite")
        benchmark_rows = {}
        for row in rows:
            key = expected_names.get(row.get("run_name"))
            if key is None or key in benchmark_rows:
                raise ValueError(
                    f"Unexpected or duplicate Google Benchmark case: {row.get('run_name')}"
                )
            if row.get("repetitions") != 1 or (
                phase == "performance" and row.get("repeats") != 1
            ):
                raise ValueError(f"Unexpected repeat count in {row.get('run_name')}")
            if phase == "performance" and not np.isfinite(
                row.get("setup_seconds", np.nan)
            ):
                raise ValueError(f"Missing setup timing in {row.get('run_name')}")
            benchmark_rows[key] = row
        if set(benchmark_rows) != set(expected_names.values()):
            raise ValueError(
                "Google Benchmark suite does not contain the expected cases"
            )
        files = {}
        records = {}
        for spec, row in benchmark_rows.items():
            case = directory / spec.relative
            trajectories = sorted(case.glob("*.performance.json"))
            if len(trajectories) != 1:
                raise ValueError(f"Expected one trajectory in {case}")
            record, hdf = validate_trajectory(
                trajectories[0], configuration, spec.n, spec.reference
            )
            if (
                record.get("basis", "constant"),
                record.get("order", 1),
                record.get("formulation", "strong-formulation"),
            ) != (spec.basis, spec.order, spec.formulation):
                raise ValueError(f"Incorrect basis, order or formulation in {case}")
            if record["strategy"] != spec.strategy or record["flags"] != spec.label:
                raise ValueError(f"Incorrect operator strategy in {case}")
            entries.append(record)
            record["repeats"] = int(row.get("repeats", row["repetitions"]))
            record["benchmark_iterations"] = int(row["iterations"])
            if "setup_seconds" in row:
                record["setup_seconds"] = float(row["setup_seconds"])
            files[spec] = hdf
            records[spec] = record
        if phase == "performance":
            comparisons = {}
            for spec, hdf in files.items():
                if spec.basis != "constant" or spec.strategy == 0:
                    continue
                default = replace(spec, strategy=0)
                comparisons[spec.relative] = compare_strategies(
                    files[default], hdf, records[default], records[spec]
                )
            equivalence_passed = all(
                result["passed"]
                for comparison in comparisons.values()
                for result in comparison.values()
            )
            (directory / "strategy-comparison.json").write_text(
                json.dumps(
                    {
                        "rtol": STRATEGY_RTOL,
                        "atol": STRATEGY_ATOL,
                        "passed": equivalence_passed,
                        "comparisons": comparisons,
                    },
                    indent=2,
                )
                + "\n"
            )
            if not equivalence_passed:
                raise ValueError(
                    "Operator strategies disagree; see strategy-comparison.json"
                )
        else:
            comparisons = {}
            for spec, hdf in files.items():
                n = spec.n
                metrics = comparisons.setdefault(spec.variant, {})
                process(hdf, plots=True)
                metrics[f"N{n}"] = compare_reference(
                    hdf,
                    reference,
                    reference_relative_tolerance,
                    reference_energy_relative_tolerance,
                )
                metrics[f"N{n}"]["vorticity_norm_t8"] = compare_vorticity_slice(
                    hdf,
                    directory / "reference-data",
                    reference_slice_relative_tolerance,
                )
                print(
                    f"Trajectory checks {spec.variant} N={n}: PASS (mass, positivity, reconstruction and incompressibility where applicable)"
                )
            gate = {
                "fluid": fluid,
                "history_relative_tolerance": reference_relative_tolerance,
                "slice_relative_tolerance": reference_slice_relative_tolerance,
                "energy_relative_tolerance": reference_energy_relative_tolerance,
                "passed": False,
            }
            try:
                failures = []
                variants = {spec.variant: spec.basis for spec in files}
                for variant, basis in variants.items():
                    try:
                        validate_reference_comparisons(
                            comparisons[variant],
                            reference_relative_tolerance,
                            reference_slice_relative_tolerance,
                            reference_energy_relative_tolerance,
                            sizes=basis_suite(basis, reference=True)[1],
                        )
                    except ReferenceValidationError as error:
                        failures.append(f"{variant}: {error}")
                if failures:
                    raise ReferenceValidationError("\n".join(failures))
                gate["passed"] = True
            finally:
                (directory / "reference-comparison.json").write_text(
                    json.dumps(comparisons, indent=2) + "\n"
                )
                (directory / "reference-validation.json").write_text(
                    json.dumps(gate, indent=2) + "\n"
                )
    except Exception as error:
        write_report(directory, phase, entries, str(error))
        raise
    write_report(directory, phase, entries)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--fluid", choices=("incompressible", "compressible"), required=True
    )
    parser.add_argument("--transport", choices=("ideal", "resistive"), required=True)
    parser.add_argument(
        "--coupling", choices=("hd", "ehd", "mhd", "fmhd"), required=True
    )
    parser.add_argument(
        "--phase", choices=("performance", "validation"), default="performance"
    )
    parser.add_argument(
        "--reference-relative-tolerance",
        type=float,
        default=None,
        help="Relative L2 limit for dissipation/enstrophy (default: 50%% for both fluids)",
    )
    parser.add_argument(
        "--reference-energy-relative-tolerance",
        type=float,
        default=REFERENCE_ENERGY_TOLERANCE,
        help="Additional strict relative L2 limit for kinetic energy (default: %(default)s)",
    )
    parser.add_argument(
        "--reference-slice-relative-tolerance",
        type=float,
        default=None,
        help="Relative L2 limit for the t=8 vorticity slice (default: 150%% incompressible, 250%% compressible)",
    )
    args = parser.parse_args()
    if args.reference_relative_tolerance is not None and (
        not np.isfinite(args.reference_relative_tolerance)
        or args.reference_relative_tolerance <= 0
    ):
        parser.error("Reference relative tolerance must be finite and positive")
    if (
        not np.isfinite(args.reference_energy_relative_tolerance)
        or args.reference_energy_relative_tolerance <= 0
    ):
        parser.error("Reference energy relative tolerance must be finite and positive")
    if args.reference_slice_relative_tolerance is not None and (
        not np.isfinite(args.reference_slice_relative_tolerance)
        or args.reference_slice_relative_tolerance <= 0
    ):
        parser.error("Reference slice relative tolerance must be finite and positive")
    try:
        campaign(
            args.binary.resolve(),
            args.output.resolve(),
            args.fluid,
            args.transport,
            args.coupling,
            args.phase,
            args.reference_relative_tolerance,
            args.reference_slice_relative_tolerance,
            args.reference_energy_relative_tolerance,
        )
    except ReferenceValidationError as error:
        raise SystemExit(str(error)) from None


if __name__ == "__main__":
    main()
