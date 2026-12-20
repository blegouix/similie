# SPDX-FileCopyrightText: 2026 Baptiste Legouix
# SPDX-License-Identifier: AGPL-3.0-or-later
# AI-GENERATED

import os
import subprocess
import sys
import tempfile
from pathlib import Path

import h5py
import numpy as np

sys.path.insert(
    0, str(Path(__file__).resolve().parents[2] / "benchmarks/taylor_green_vortex")
)
from ci_campaign import basis_suite, suite_cases, validate_trajectory

binary = Path(sys.argv[1]).resolve()

with tempfile.TemporaryDirectory() as work:

    def run(*flags, valid=True, env=None):
        result = subprocess.run(
            [binary, *flags], cwd=work, env=env, capture_output=True, text=True
        )
        if (result.returncode == 0) != valid:
            raise AssertionError((flags, result.stdout, result.stderr))
        return result.stdout

    # Coupled directions, variable volume and a nontrivial seam. Both
    # solves must give the same vorticity cochains.
    mesh = Path(work) / "displacement.txt"
    x, y, z = 2 * np.pi * np.indices((8, 8, 8)).reshape(3, -1) / 8
    displacement = np.column_stack(
        (0.03 * np.sin(y) + 0.02 * np.sin(x), 0.02 * np.sin(z), 0.01 * np.sin(x))
    )
    np.savetxt(mesh, displacement)
    run("--strong-formulation", "--N=8", f"--mesh-displacement={mesh}", "--validate")
    # With nonconstant geometry the basis transfer and physical
    # reconstruction do not commute. An incorrect order breaks dW=0.
    run(
        "--strong-formulation",
        "--basis=splines",
        "--order=3",
        "--N=8",
        f"--mesh-displacement={mesh}",
        "--validate",
    )
    mapped = []
    for mode in ("--feec", "--feec-mixed"):
        directory = Path(work) / "mapped" / mode
        run(
            mode,
            "--N=8",
            f"--mesh-displacement={mesh}",
            "--monitor",
            f"--output-dir={directory}",
            "--benchmark_min_time=1x",
        )
        (path,) = directory.glob("*.h5")
        with h5py.File(path) as data:
            np.testing.assert_allclose(
                data["position"][:].reshape(-1, 3),
                np.column_stack((x, y, z)) - np.pi + displacement,
                atol=1e-14,
            )
            mapped.append(data["final_state"][:])
    np.testing.assert_allclose(*mapped, rtol=1e-9, atol=1e-9)
    # Exercise both velocity representations, all field sectors and the
    # scalar Gauss solve on a periodic mesh with spatially varying volume.
    for fluid in ("--compressible", "--incompressible"):
        for coupling in ("--hd", "--ehd", "--mhd", "--fmhd"):
            for transport in ("--ideal", "--resistive"):
                if coupling == "--hd" and transport == "--resistive":
                    continue
                run(
                    "--feec",
                    "--N=8",
                    fluid,
                    coupling,
                    transport,
                    f"--mesh-displacement={mesh}",
                    "--validate",
                )
    # For a nonlocal scalar Hodge, the electrostatic work pairs charge
    # rate with the transpose applied to the potential.
    run(
        "--strong-formulation",
        "--compressible",
        "--ehd",
        "--resistive",
        "--basis=lagrange",
        "--order=2",
        "--N=8",
        f"--mesh-displacement={mesh}",
        "--validate",
    )
    displacement[:, 0] = 2 * np.sin(x)
    np.savetxt(mesh, displacement)
    run("--feec", "--N=8", f"--mesh-displacement={mesh}", "--validate", valid=False)

    # On an odd grid there is no real Nyquist mode. The two Fourier
    # codifferentials coincide, as does the projected nonlinear product.
    odd = []
    for formulation in ("strong-formulation", "feec"):
        directory = Path(work) / "odd" / formulation
        run(
            "--basis=fourier",
            f"--{formulation}",
            "--N=9",
            "--no-snapshots",
            f"--output-dir={directory}",
            "--benchmark_min_time=5x",
        )
        (path,) = directory.glob("*.performance.json")
        record, hdf = validate_trajectory(path, "incompressible_ideal_hd", 9)
        with h5py.File(hdf) as data:
            odd.append((record["final_time"], data["final_state"][:]))
    for strong, weak in zip(*odd):
        np.testing.assert_allclose(strong, weak, atol=1e-10, rtol=1e-10)

    # Export at every reference target must preserve the state, the
    # monitored RHS used by stage zero and the elliptic reconstruction.
    histories = []
    for snapshots in (True, False):
        directory = Path(work) / f"reference-{snapshots}"
        run(
            "--basis=splines",
            "--order=3",
            "--feec",
            "--N=8",
            "--reference",
            "--reference-final-time=0.07",
            f"--output-dir={directory}",
            *([] if snapshots else ["--no-snapshots"]),
        )
        (path,) = directory.glob("*.h5")
        with h5py.File(path) as data:
            histories.append((data["final_state"][:], data["monitors"][:, :6]))
            if snapshots:
                for index, time in enumerate((0, 0.033, 0.066, 0.07)):
                    group = data[f"snapshot_{index}"]
                    np.testing.assert_allclose(group["time"][()], time)
                    assert np.isfinite(group["pressure"][:]).all()
    for exported, unexported in zip(*histories):
        np.testing.assert_allclose(exported, unexported, atol=1e-10, rtol=1e-10)

    for reference, count in ((False, 26), (True, 8)):
        flags = ["--ci-suite", "--benchmark_list_tests"]
        if reference:
            flags.append("--reference-suite")
        names = run(*flags).splitlines()
        expected = [
            spec.benchmark_name("incompressible_ideal_hd") + "/manual_time"
            for spec in suite_cases(reference)
        ]
        assert len(set(names)) == len(names) == count, names
        assert set(names) == set(expected), (names, expected)
        fine = {name for name in names if "/N128/" in name}
        assert len(fine) == (1 if reference else 13)
        assert set(run(*flags, "--N=128").splitlines()) == fine
        if reference:
            assert "/constant-1-strong-formulation/" in next(iter(fine))
        else:
            assert fine == {
                name.replace("/N64/", "/N128/") for name in names if "/N64/" in name
            }
    filtered = run(
        "--ci-suite", "--benchmark_list_tests", "--benchmark_filter=/splines-3-feec/"
    )
    assert filtered.count("/N64/") == filtered.count("/N128/") == 1, filtered
    # Independent periodic mode calculation at N=8 after five SSPRK3 steps.
    # Invert the linear DEC symbols mode by mode, evaluate the product at
    # the integration points and apply the transpose and inverse Gram.
    # Check kinetic energy and its negative derivative, including the
    # projection error in the strong discrete Hodge pairing.
    histories_at_five = {
        ("lagrange", "strong-formulation"): (0.10344186469505, 0.001423306374177),
        ("lagrange", "feec"): (0.12015079052517, 0.000524081383913),
        ("splines", "strong-formulation"): (0.11453876501765, 0.001114657755788),
        ("splines", "feec"): (0.12362667229940, 0.000540508062331),
        ("fourier", "strong-formulation"): (0.11391080740625, 0.002255095978738),
        ("fourier", "feec"): (0.12440477931327, 0.000542359528789),
    }
    for basis, order in (
        ("constant", 1),
        ("lagrange", 2),
        ("splines", 3),
        ("fourier", 1),
    ):
        sizes = (64, 128) if basis == "constant" else (64,)
        assert basis_suite(basis, reference=True) == (order, sizes)
        assert basis_suite(basis) == (order, (64, 128))
        flags = [f"--basis={basis}", f"--order={order}"]
        for suite, count in (("--strategy-suite", 7), ("--reference-suite", 1)):
            cases = run(
                *flags,
                suite,
                "--benchmark_list_tests",
                *(["--N=64"] if len(sizes) == 1 else []),
            )
            assert cases.count("/N64/") == count, cases
            assert cases.count("/N128/") == (count if basis == "constant" else 0), cases
        states = {}
        for formulation in ("strong-formulation", "feec"):
            directory = Path(work) / basis / formulation
            run(
                *flags,
                f"--{formulation}",
                "--N=8",
                "--monitor",
                "--no-snapshots",
                f"--output-dir={directory}",
                "--benchmark_min_time=5x",
            )
            (path,) = directory.glob("*.performance.json")
            record, hdf = validate_trajectory(path, "incompressible_ideal_hd", 8)
            assert (record["basis"], record["order"]) == (basis, order)
            assert record["formulation"] == formulation
            if formulation == "feec":
                assert record["laplacian"] == "direct"
            elif basis != "constant":
                assert record["laplacian"] == (
                    "spectral" if basis == "fourier" else "line-stencil"
                )
            with h5py.File(hdf) as data:
                states[formulation] = data["final_state"][:]
                if basis != "constant":
                    np.testing.assert_allclose(
                        data["monitors"][-1, [1, 3]],
                        histories_at_five[basis, formulation],
                        atol=1e-10,
                        rtol=0,
                    )
                if formulation == "feec":
                    # The integrated interior product does no work. In periodic
                    # unforced flow only viscosity dissipates kinetic energy.
                    monitors = data["monitors"][:]
                    np.testing.assert_allclose(
                        monitors[:, 3], monitors[:, 5], atol=1e-10, rtol=0
                    )
            if basis == "splines":
                for strategy in (
                    "--staged-weighted-levi-civita-discrete-hodge-star",
                    "--staged-laplacian",
                ):
                    staged = directory / strategy
                    run(
                        *flags,
                        f"--{formulation}",
                        strategy,
                        "--N=8",
                        "--monitor",
                        "--no-snapshots",
                        f"--output-dir={staged}",
                        "--benchmark_min_time=5x",
                    )
                    (path,) = staged.glob("*.performance.json")
                    record, hdf = validate_trajectory(
                        path, "incompressible_ideal_hd", 8
                    )
                    assert record["laplacian"] == (
                        "direct"
                        if formulation == "feec"
                        else "staged"
                        if strategy == "--staged-laplacian"
                        else "direct"
                    )
                    with h5py.File(hdf) as data:
                        np.testing.assert_allclose(
                            data["final_state"][:],
                            states[formulation],
                            atol=1e-10,
                            rtol=1e-10,
                        )
        mixed = Path(work) / basis / "mixed"
        run(
            *flags,
            "--feec-mixed",
            "--N=8",
            "--monitor",
            "--no-snapshots",
            f"--output-dir={mixed}",
            "--benchmark_min_time=5x",
        )
        (path,) = mixed.glob("*.performance.json")
        record, hdf = validate_trajectory(path, "incompressible_ideal_hd", 8)
        assert record["laplacian"] == "mixed"
        with h5py.File(hdf) as data:
            np.testing.assert_allclose(
                data["final_state"][:], states["feec"], atol=1e-10, rtol=1e-10
            )
        # The lumped graph used for high-order vector solves on CI meshes
        # must preserve the consistent mixed solution for every basis.
        methods = ["lumped-graph"] if basis != "constant" else []
        if basis == "splines":
            methods.extend(("identity", "mass", "graph", "triangular"))
        for method in methods:
            directory = Path(work) / basis / method
            run(
                *flags,
                "--feec-mixed",
                "--N=8",
                "--monitor",
                "--no-snapshots",
                f"--output-dir={directory}",
                "--benchmark_min_time=5x",
                env=os.environ
                | {
                    "SIMILIE_FEEC_PRECONDITIONER": method,
                    "SIMILIE_CHEBYSHEV_ITERATIONS": "4",
                },
            )
            (path,) = directory.glob("*.performance.json")
            _, hdf = validate_trajectory(path, "incompressible_ideal_hd", 8)
            with h5py.File(hdf) as data:
                np.testing.assert_allclose(
                    data["final_state"][:], states["feec"], atol=1e-10, rtol=1e-10
                )
        same = np.allclose(
            states["strong-formulation"], states["feec"], atol=1e-10, rtol=1e-10
        )
        # Fourier projection now includes the real Nyquist pair in both
        # formulations. Their mass ratios in the codifferential agree.
        assert same == (basis in ("constant", "fourier")), basis
        cases = run(
            *flags, "--feec", "--N=64", "--strategy-suite", "--benchmark_list_tests"
        )
        assert cases.count("/N64/") == 2, cases
        assert "--diagonal-reduction+--diagonal-reconstruction" in cases
        if basis != "constant":
            # Energy exchange uses the discrete Hodge pairing, while the
            # Lorentz force and constitutive laws use point samples.
            run(*flags, "--N=8", "--fmhd", "--resistive", "--validate")
            for fluid in ("--incompressible", "--compressible"):
                run(*flags, fluid, "--N=8", "--validate")
            run(*flags, "--feec", "--N=8", "--compressible", "--validate")
            run(*flags, "--feec", "--N=8", "--fmhd", "--resistive", "--validate")
    for basis in ("lagrange", "splines"):
        run(f"--basis={basis}", "--feec", "--N=8", "--validate")
    # Both velocity representations drive magnetic Lie transport. Resistive
    # runs also check closure and power exchange with the additional d(eta J).
    for fluid in ("--incompressible", "--compressible"):
        run(
            "--basis=lagrange",
            "--order=2",
            "--N=8",
            fluid,
            "--mhd",
            "--resistive",
            "--validate",
        )
        run(
            "--feec",
            "--basis=splines",
            "--order=3",
            "--N=8",
            fluid,
            "--mhd",
            "--resistive",
            "--validate",
        )
    for coupling in ("--mhd", "--ehd"):
        run("--feec", "--basis=splines", "--order=3", "--N=8", coupling, "--validate")
    # EHD exercises scalar electrostatics and vector-potential reconstruction
    # in the same time step. Validation also checks the pressure solve.
    run(
        "--feec-mixed",
        "--basis=splines",
        "--order=3",
        "--N=8",
        "--ehd",
        "--validate",
    )
    ehd = ["--feec-mixed", "--basis=splines", "--order=3", "--N=8", "--ehd"]
    trajectories = []
    for method in ("graph", "hybrid"):
        directory = Path(work) / "ehd" / method
        env = os.environ | {"SIMILIE_FEEC_PRECONDITIONER": method}
        env.pop("SIMILIE_SOLVER", None)
        if method == "hybrid":
            run(*ehd, "--validate", env=env)
        run(
            *ehd,
            "--no-snapshots",
            f"--output-dir={directory}",
            "--benchmark_min_time=5x",
            env=env,
        )
        (path,) = directory.glob("*.performance.json")
        record, hdf = validate_trajectory(path, "incompressible_ideal_ehd", 8)
        assert record["electric_poisson_iterations"] > 0
        assert record["reconstruction_iterations"] > 0
        with h5py.File(hdf) as data:
            trajectories.append(
                (
                    record["final_time"],
                    data["final_state"][:],
                    data["final_electromagnetic_state"][:],
                )
            )
    for graph, hybrid in zip(*trajectories):
        np.testing.assert_allclose(graph, hybrid, atol=1e-10, rtol=1e-10)
    for flag in (
        "--ci-suite --basis=splines",
        "--strong-formulation --feec",
        "--strong-formulation --feec-mixed",
        "--feec --feec-mixed",
        "--feec-mixed --feec",
        "--basis=unknown",
        "--order=0",
        "--basis=lagrange --order=3",
        "--basis=splines --order=2",
        "--basis=fourier --order=2",
    ):
        run(*flag.split(), "--benchmark_list_tests", valid=False)
