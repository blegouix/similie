# SPDX-FileCopyrightText: 2026 Baptiste Legouix
# SPDX-License-Identifier: AGPL-3.0-or-later
# AI-GENERATED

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

    def run(*flags, valid=True):
        result = subprocess.run(
            [binary, *flags], cwd=work, capture_output=True, text=True
        )
        if (result.returncode == 0) != valid:
            raise AssertionError((flags, result.stdout, result.stderr))
        return result.stdout

    # On an odd grid there is no real Nyquist mode. Fourier projection
    # then agrees with the inverse-mass-weighted transpose of observation,
    # including in the nonlinear vertex product.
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
            if basis != "constant":
                assert record["laplacian"] == (
                    "spectral" if basis == "fourier" else "line-stencil"
                )
            with h5py.File(hdf) as data:
                states[formulation] = data["final_state"][:]
                if formulation == "feec":
                    # The weak interior product does no work. In periodic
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
                    assert record["laplacian"] in ("direct", "staged")
                    with h5py.File(hdf) as data:
                        np.testing.assert_allclose(
                            data["final_state"][:],
                            states[formulation],
                            atol=1e-10,
                            rtol=1e-10,
                        )
        same = np.allclose(
            states["strong-formulation"], states["feec"], atol=1e-10, rtol=1e-10
        )
        assert same == (basis == "constant"), basis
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
    for coupling in ("--mhd", "--ehd"):
        run("--feec", "--basis=splines", "--order=3", "--N=8", coupling, "--validate")
    for flag in (
        "--ci-suite --basis=splines",
        "--strong-formulation --feec",
        "--basis=unknown",
        "--order=0",
        "--basis=lagrange --order=3",
        "--basis=splines --order=2",
        "--basis=fourier --order=2",
    ):
        run(*flag.split(), "--benchmark_list_tests", valid=False)
