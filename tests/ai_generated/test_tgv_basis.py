# SPDX-FileCopyrightText: 2026 Baptiste Legouix
# SPDX-License-Identifier: AGPL-3.0-or-later
# AI-GENERATED

import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(
    0, str(Path(__file__).resolve().parents[2] / "benchmarks/taylor_green_vortex")
)
from ci_campaign import basis_suite, validate_trajectory

binary = Path(sys.argv[1]).resolve()

with tempfile.TemporaryDirectory() as work:

    def run(*flags, valid=True):
        result = subprocess.run(
            [binary, *flags], cwd=work, capture_output=True, text=True
        )
        if (result.returncode == 0) != valid:
            raise AssertionError((flags, result.stdout, result.stderr))
        return result.stdout

    for basis, order in (
        ("constant", 1),
        ("lagrange", 2),
        ("splines", 3),
        ("fourier", 1),
    ):
        sizes = (64, 128) if basis == "constant" else (64,)
        assert basis_suite(basis) == (order, sizes)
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
        directory = Path(work) / basis
        run(
            *flags,
            "--N=8",
            "--monitor",
            "--no-snapshots",
            f"--output-dir={directory}",
            "--benchmark_min_time=5x",
        )
        (path,) = directory.glob("*.performance.json")
        record, _ = validate_trajectory(path, "incompressible_ideal_hd", 8)
        assert (record["basis"], record["order"]) == (basis, order)
        if basis != "constant":
            # Energy exchange uses the discrete Hodge pairing, while the
            # Lorentz force and constitutive laws use point samples.
            run(*flags, "--N=8", "--fmhd", "--resistive", "--validate")
            for fluid in ("--incompressible", "--compressible"):
                run(*flags, fluid, "--N=8", "--validate")
    for flag in (
        "--basis=unknown",
        "--order=0",
        "--basis=lagrange --order=3",
        "--basis=splines --order=2",
        "--basis=fourier --order=2",
    ):
        run(*flag.split(), "--benchmark_list_tests", valid=False)
