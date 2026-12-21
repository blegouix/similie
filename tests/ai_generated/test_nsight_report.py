# SPDX-FileCopyrightText: 2026 Baptiste Legouix
# SPDX-License-Identifier: AGPL-3.0-or-later
# AI-GENERATED
"""Check region-specific sampling, timing attribution and compact reports."""

import copy
import csv
import json
import os
from pathlib import Path
import signal
import sqlite3
import subprocess
import sys
import tempfile
import textwrap
import time
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

sys.path.insert(
    0, str(Path(__file__).resolve().parents[2] / "benchmarks/taylor_green_vortex")
)
from nsight_report import (
    CORE_METRICS,
    LAUNCH_METRICS,
    METRICS,
    case_specs,
    combined_rows,
    compute_command,
    compute_groups,
    hot_groups,
    hottest_kernels,
    limiting_metrics,
    main as nsight_main,
    metric_cells,
    merge_hot_samples,
    profile_cases,
    read_compute_report,
    reconcile_compute_invocations,
    write_combined_report,
)
from nsys_report import (
    LAUNCH_COLUMNS,
    compatible_fft_names,
    iteration_profiles,
    profile_command,
    resolve_fft_stages,
    summarize_profile,
    validate_iteration_setup,
)

CASE = "TaylorGreen/N=64/constant-1-strong-formulation+default"
SYMBOL = "_Zprobe_full_symbol"


class IterationSetupExclusion(unittest.TestCase):
    def test_rejects_lazy_cache_builds_in_iterations(self):
        for label in (
            "similie_cache_operator_stencils",
            "periodic_poisson_preconditioner",
        ):
            with self.subTest(label=label):
                cases = {
                    CASE: {
                        "regions": [
                            {
                                "name": CASE + "/iteration/solver",
                                "kernels": [{"label": label}],
                            }
                        ]
                    }
                }
                with self.assertRaisesRegex(ValueError, "Setup kernel"):
                    validate_iteration_setup(cases)

    def test_rejects_monitoring_inside_iteration(self):
        cases = {
            CASE: {
                "regions": [
                    {
                        "name": CASE + "/iteration/monitoring",
                        "kernels": [],
                    }
                ]
            }
        }
        with self.assertRaisesRegex(ValueError, "Non-iteration work"):
            validate_iteration_setup(cases)


class ComputeLabelReconciliation(unittest.TestCase):
    def test_compute_keeps_independent_fft_direction(self):
        region = CASE + "/iteration/solver"
        forward = "KokkosFFT::exec_plan[TPL_cufftExecD2Z]"
        inverse = "KokkosFFT::exec_plan[TPL_cufftExecZ2D]"
        plan = dict(
            kernel_invocations={SYMBOL: 1},
            sample_invocations=[[region, forward, SYMBOL, 1]],
        )
        sample = dict(region=region, label=inverse, symbol=SYMBOL, action_index=1)
        reconcile_compute_invocations(
            plan, dict(symbols=[SYMBOL], invocations=[1]), [sample]
        )
        self.assertEqual(sample["label"], inverse)

    def test_uses_invocation_to_reconcile_a_unique_label_mismatch(self):
        plan = {
            "kernel_invocations": {SYMBOL: 1},
            "sample_invocations": [
                [CASE + "/iteration/solver", "operation", SYMBOL, 1]
            ],
        }
        group = {"symbols": [SYMBOL], "invocations": [1]}
        samples = [
            dict(
                region=CASE + "/iteration/solver",
                label="different-nvtx-label",
                symbol=SYMBOL,
                action_index=1,
            )
        ]

        reconcile_compute_invocations(plan, group, samples)

        self.assertEqual(samples[0]["label"], "operation")

    def test_uses_distinct_invocations_to_resolve_repeated_symbol_labels(self):
        plan = {
            "kernel_invocations": {SYMBOL: 2},
            "sample_invocations": [
                [CASE + "/iteration/solver", "operation-a", SYMBOL, 1],
                [CASE + "/iteration/solver", "operation-b", SYMBOL, 2],
            ],
        }
        group = {"symbols": [SYMBOL], "invocations": [1, 2]}
        samples = [
            dict(
                region=CASE + "/iteration/solver",
                label="different-nvtx-label",
                symbol=SYMBOL,
                action_index=1,
            ),
            dict(
                region=CASE + "/iteration/solver",
                label="different-nvtx-label",
                symbol=SYMBOL,
                action_index=2,
            ),
        ]

        reconcile_compute_invocations(plan, group, samples)

        self.assertEqual(
            [sample["label"] for sample in samples],
            ["operation-a", "operation-b"],
        )


class ComputeTimeoutDefault(unittest.TestCase):
    def test_cli_allows_large_n128_counter_batches(self):
        with tempfile.TemporaryDirectory() as temporary:
            with (
                patch(
                    "sys.argv",
                    [
                        "nsight_report.py",
                        "compute",
                        "--output",
                        temporary,
                        "--binary",
                        "unused",
                        "--fluid",
                        "incompressible",
                        "--transport",
                        "ideal",
                        "--coupling",
                        "hd",
                    ],
                ),
                patch("nsight_report.profile_cases") as profile_cases,
            ):
                nsight_main()
        self.assertEqual(profile_cases.call_args.args[5], 3600)


class ComputeSamplingPlan(unittest.TestCase):
    def test_exact_filters_cover_targets_without_extra_calls(self):
        plan = dict(
            sample_groups=[
                dict(symbols=[SYMBOL], invocations=[1, 4, 5]),
                dict(symbols=["_Zshort_kernel"], invocations=[1]),
            ],
            kernel_invocations={SYMBOL: 6, "_Zshort_kernel": 1},
        )
        groups = compute_groups(plan)
        self.assertEqual(len(groups), 2)
        group = groups[0]
        self.assertEqual(group["invocations"], [1, 4, 5])
        self.assertEqual(group["launches"], 3)
        captured = {
            (symbol, index)
            for group in groups
            for symbol in group["symbols"]
            for index in group["invocations"]
            if index <= plan["kernel_invocations"][symbol]
        }
        requested = {
            (symbol, index)
            for original in plan["sample_groups"]
            for symbol in original["symbols"]
            for index in original["invocations"]
        }
        self.assertEqual(requested, captured)
        command = compute_command(
            Path("binary"),
            Path("output"),
            CASE,
            64,
            (),
            "incompressible",
            "ideal",
            "hd",
            [1],
            groups[0],
        )
        self.assertIn("--launch-count=3", command)

    def test_large_groups_split_without_losing_or_adding_samples(self):
        for symbols, invocations in (
            ([f"_Zkernel_{index}" for index in range(71)], [1, 4, 7]),
            ([SYMBOL], list(range(1, 75))),
        ):
            with self.subTest(symbols=len(symbols), invocations=len(invocations)):
                groups = compute_groups(
                    dict(sample_groups=[dict(symbols=symbols, invocations=invocations)])
                )
                captured = []
                for group in groups:
                    pairs = [
                        (symbol, index)
                        for symbol in group["symbols"]
                        for index in group["invocations"]
                    ]
                    self.assertEqual(group["launches"], len(pairs))
                    self.assertLessEqual(len(pairs), 32)
                    captured.extend(pairs)
                requested = {
                    (symbol, index) for symbol in symbols for index in invocations
                }
                self.assertEqual(set(captured), requested)
                self.assertEqual(len(captured), len(requested))

    def test_empty_plan_has_no_batches(self):
        self.assertEqual(compute_groups(dict(sample_groups=[])), [])

    def test_core_union_covers_samples_and_counts_only_existing_calls(self):
        plan = dict(
            sample_groups=[
                dict(symbols=[SYMBOL], invocations=[1, 4, 5]),
                dict(symbols=["_Zshort_kernel"], invocations=[1]),
            ],
            kernel_invocations={SYMBOL: 6, "_Zshort_kernel": 1},
        )
        groups = compute_groups(plan, combine=True)
        self.assertEqual(len(groups), 1)
        self.assertEqual(groups[0]["launches"], 4)
        captured = {
            (symbol, index)
            for symbol in groups[0]["symbols"]
            for index in groups[0]["invocations"]
            if index <= plan["kernel_invocations"][symbol]
        }
        self.assertEqual(
            captured, {(SYMBOL, 1), (SYMBOL, 4), (SYMBOL, 5), ("_Zshort_kernel", 1)}
        )

    def test_core_union_amortizes_setup_across_large_capture(self):
        plan = dict(
            sample_groups=[
                dict(symbols=["first"], invocations=list(range(1, 17))),
                dict(symbols=["second"], invocations=list(range(17, 33))),
            ],
            kernel_invocations={"first": 32, "second": 32},
        )
        groups = compute_groups(plan, combine=True)
        self.assertEqual(len(groups), 1)
        self.assertEqual(groups[0]["launches"], 64)

    def test_failed_capture_stops_before_starting_another_case(self):
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary)
            directory = output / "performance/nsys"
            directory.mkdir(parents=True)
            plan = dict(
                sample_groups=[dict(symbols=[SYMBOL], invocations=[1])],
                kernel_invocations={SYMBOL: 1},
                sample_ranges=[1],
            )
            (directory / "timings.json").write_text(
                json.dumps(dict(cases={CASE: plan, "next": plan}))
            )
            with (
                patch("nsight_report.profiling_environment", return_value={}),
                patch(
                    "nsight_report.case_specs",
                    return_value=[
                        (CASE, "first", 64, ()),
                        ("next", "second", 64, ()),
                    ],
                ),
                patch(
                    "nsight_report.execute", side_effect=RuntimeError("capture failed")
                ) as execute,
                self.assertRaisesRegex(RuntimeError, "capture failed"),
            ):
                profile_cases(
                    Path("binary"),
                    output,
                    "incompressible",
                    "ideal",
                    "hd",
                    detail="core",
                )
            self.assertEqual(execute.call_count, 1)
            result = json.loads((output / "ncu/results.json").read_text())
            self.assertEqual(result["cases"], {CASE: []})
            self.assertEqual(result["errors"], [CASE + ": capture failed"])

    def test_invalid_batch_size_is_rejected(self):
        with self.assertRaises(ValueError):
            compute_groups(dict(sample_groups=[]), max_launches=0)

    def test_missing_launch_count_rejects_a_truncated_plan(self):
        with self.assertRaises(ValueError):
            compute_groups(
                dict(
                    sample_groups=[dict(symbols=[SYMBOL], invocations=[1, 4])],
                    kernel_invocations={SYMBOL: 3},
                )
            )

    def test_older_captures_keep_their_exact_groups(self):
        groups = [
            dict(symbols=[SYMBOL], invocations=[1, 4]),
            dict(symbols=["_Zshort_kernel"], invocations=[1]),
        ]
        self.assertEqual(
            compute_groups(dict(sample_groups=groups)),
            [dict(groups[0], launches=2), dict(groups[1], launches=1)],
        )


def capture_fixture(path):
    tid = (1 << 24) + 7
    with sqlite3.connect(path) as connection:
        connection.executescript("""
            CREATE TABLE StringIds(id INTEGER PRIMARY KEY,value TEXT);
            CREATE TABLE NVTX_EVENTS(start INTEGER,end INTEGER,eventType INTEGER,text TEXT,globalTid INTEGER,textId INTEGER,domainId INTEGER);
            CREATE TABLE CUPTI_ACTIVITY_KIND_RUNTIME(start INTEGER,end INTEGER,globalTid INTEGER,correlationId INTEGER);
            CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL(start INTEGER,end INTEGER,deviceId INTEGER,correlationId INTEGER,globalPid INTEGER,mangledName INTEGER,demangledName INTEGER);
        """)
        connection.executemany(
            "INSERT INTO StringIds VALUES(?,?)",
            [(1, SYMBOL), (2, "void Kokkos::generic_kernel()")],
        )
        correlation = 0

        def region(start, end, name):
            connection.execute(
                "INSERT INTO NVTX_EVENTS VALUES(?,?,59,?,?,NULL,0)",
                (start, end, name, tid),
            )

        def launch(host, start, end):
            nonlocal correlation
            correlation += 1
            connection.execute(
                "INSERT INTO CUPTI_ACTIVITY_KIND_RUNTIME VALUES(?,?,?,?)",
                (host, host + 1, tid, correlation),
            )
            connection.execute(
                "INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES(?,?,0,?,?,1,2)",
                (start, end, correlation, 1 << 24),
            )

        region(0, 90, CASE + "/setup")
        region(10, 40, "similie_setup")
        launch(20, 50, 60)
        for base, gpu in ((100, 1000), (500, 2000)):
            region(base, base + 300, CASE + "/iteration")
            region(base + 5, base + 205, CASE + "/iteration/solver")
            region(base + 10, base + 100, CASE + "/iteration/solver/A")
            region(base + 20, base + 40, "similie_probe")
            launch(base + 25, gpu, gpu + 10)
            if base == 100:
                region(base + 50, base + 70, "similie_probe")
                launch(base + 55, gpu + 5, gpu + 15)
                region(base + 80, base + 90, "library_probe")
                launch(base + 85, gpu + 15, gpu + 25)
            region(base + 110, base + 200, CASE + "/iteration/solver/B")
            region(base + 120, base + 140, "similie_probe")
            launch(
                base + 125,
                gpu + 30 if base == 100 else gpu + 20,
                gpu + 40 if base == 100 else gpu + 30,
            )
    return iteration_profiles(path)


class SystemsSummary(unittest.TestCase):
    def test_fft_first_symbol_can_have_the_wrong_direction(self):
        forward = "KokkosFFT::exec_plan[TPL_cufftExecD2Z]"
        inverse = "KokkosFFT::exec_plan[TPL_cufftExecZ2D]"
        real = ("_Z14vector_fft_r2c", "vector_fft_r2c")
        complex_fft = ("_Z11regular_fft", "regular_fft")
        back = ("_Z14vector_fft_c2r", "vector_fft_c2r")
        names = [real, back, complex_fft]
        self.assertEqual(compatible_fft_names(inverse, 0, 2, names), [complex_fft])
        self.assertEqual(compatible_fft_names(inverse, 2, 2, names), [back])
        self.assertEqual(compatible_fft_names(forward, 0, 2, names), [real])
        self.assertEqual(compatible_fft_names(forward, 1, 2, names), [complex_fft])

    def test_fft_stage_recovers_a_persistently_stale_symbol(self):
        forward = "KokkosFFT::exec_plan[TPL_cufftExecD2Z]"
        inverse = "KokkosFFT::exec_plan[TPL_cufftExecZ2D]"
        real = ("_Z14vector_fft_r2c", "vector_fft_r2c")
        complex_fft = ("_Z11regular_fft", "regular_fft")
        back = ("_Z14vector_fft_c2r", "vector_fft_c2r")
        shape = (62, 0, 16384, 66, 1, 1, 32, 8, 1)
        conversion_shape = (56, 0, 8192, 512, 1, 1, 8, 8, 1)
        stale = (CASE, 0, inverse, 0, shape)
        donor = (CASE, 0, forward, 1, shape)
        stages = {
            stale: {real: 100},
            (CASE, 0, inverse, 1, conversion_shape): {back: 100},
            donor: {complex_fft: 100},
        }
        self.assertEqual(resolve_fft_stages(stages)[stale], complex_fft)

        del stages[donor]
        stages[CASE, 1, forward, 1, shape] = {complex_fft: 100}
        stages[CASE, 0, forward, 1, conversion_shape] = {complex_fft: 100}
        self.assertNotIn(stale, resolve_fft_stages(stages))

    def test_unresolved_fft_launch_preserves_timing_and_can_be_recovered(self):
        inverse = "KokkosFFT::exec_plan[TPL_cufftExecZ2D]"
        real = "_Z14vector_fft_r2c"
        back = "_Z14vector_fft_c2r"
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "capture.sqlite"
            capture_fixture(path)
            with sqlite3.connect(path) as db:
                for column in LAUNCH_COLUMNS:
                    db.execute(
                        f"ALTER TABLE CUPTI_ACTIVITY_KIND_KERNEL ADD {column} INTEGER DEFAULT 1"
                    )
                db.execute("INSERT INTO StringIds VALUES(3, ?)", (real,))
                db.execute(
                    "UPDATE NVTX_EVENTS SET text=? WHERE text='library_probe'",
                    (inverse,),
                )
                db.execute(
                    "UPDATE CUPTI_ACTIVITY_KIND_KERNEL SET mangledName=3 WHERE correlationId=4"
                )

            plan = iteration_profiles(path)[CASE]
            self.assertEqual(plan["unresolved_fft_stages"], 1)
            region = CASE + "/iteration/solver"
            sample = next(
                row for row in plan["launch_samples"] if row["label"] == inverse
            )
            self.assertNotEqual(sample["symbol"], real)
            self.assertEqual(sample["metrics"]["Registers/thread"], 1)
            self.assertIn((region, inverse, sample["symbol"]), plan["targets"])
            stage = (CASE, 0, inverse, 0, (1,) * len(LAUNCH_COLUMNS))
            resolver = Mock(return_value={stage: (back, "vector_fft_c2r")})
            repaired = iteration_profiles(path, fft_name_resolver=resolver)[CASE]
            resolver.assert_called_once_with([stage])
            self.assertNotIn("unresolved_fft_stages", repaired)
            self.assertIn([region, inverse, back, 1], repaired["sample_invocations"])
            original = next(row for row in plan["regions"] if row["name"] == region)
            recovered = next(
                row for row in repaired["regions"] if row["name"] == region
            )
            self.assertEqual(original["gpu_ns"], recovered["gpu_ns"])
            self.assertEqual(
                sum(k["total_ns"] for k in original["kernels"]),
                sum(k["total_ns"] for k in recovered["kernels"]),
            )

    def test_fft_stage_names_follow_direction_position_and_launch_shape(self):
        forward = "KokkosFFT::exec_plan[TPL_cufftExecD2Z]"
        inverse = "KokkosFFT::exec_plan[TPL_cufftExecZ2D]"
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "capture.sqlite"
            capture_fixture(path)
            with sqlite3.connect(path) as db:
                for column in LAUNCH_COLUMNS:
                    db.execute(
                        f"ALTER TABLE CUPTI_ACTIVITY_KIND_KERNEL ADD {column} INTEGER DEFAULT 1"
                    )
                db.execute("INSERT INTO StringIds VALUES(3, 'other_kernel')")
                db.execute(
                    "UPDATE NVTX_EVENTS SET text=? WHERE text='similie_probe'",
                    (forward,),
                )
                db.execute(
                    "UPDATE NVTX_EVENTS SET text=? WHERE text='library_probe'",
                    (inverse,),
                )
                # First forward transform has two stages. The next transform's
                # first stage is incorrectly named after the second stage.
                db.execute(
                    "UPDATE CUPTI_ACTIVITY_KIND_KERNEL SET mangledName=3 WHERE correlationId IN (3,4,5)"
                )
                db.execute(
                    "UPDATE CUPTI_ACTIVITY_KIND_KERNEL SET gridX=2 WHERE correlationId=5"
                )
                db.execute(
                    "INSERT INTO CUPTI_ACTIVITY_KIND_RUNTIME VALUES(130,131,?,8)",
                    ((1 << 24) + 7,),
                )
                db.execute(
                    "INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL(start,end,deviceId,correlationId,globalPid,mangledName,demangledName) VALUES(1010,1011,0,8,?,3,2)",
                    (1 << 24,),
                )
            plan = iteration_profiles(path)[CASE]
        self.assertEqual(plan["fft_symbol_corrections"], 1)
        self.assertEqual(plan["kernel_invocations"], {SYMBOL: 2, "other_kernel": 3})
        region = CASE + "/iteration/solver"
        self.assertIn([region, forward, "other_kernel", 1], plan["sample_invocations"])
        self.assertIn([region, inverse, "other_kernel", 2], plan["sample_invocations"])

    def test_capture_starts_after_setup_and_stops_before_finalization(self):
        with tempfile.TemporaryDirectory() as temporary:
            with patch("nsys_report.profiling_environment", return_value={}):
                command, environment = profile_command(["binary"], Path(temporary))
        self.assertIn("--capture-range=nvtx", command)
        self.assertIn("--nvtx-capture=similie_tgv_iterations", command)
        self.assertIn("--capture-range-end=stop", command)
        self.assertEqual(environment["NSYS_NVTX_PROFILER_REGISTER_ONLY"], "0")

    def test_export_uses_launch_attribution_without_generic_projection_reports(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            (directory / "tgv.nsys-rep").touch()
            expected = capture_fixture(directory / "tgv.sqlite")
            with sqlite3.connect(directory / "tgv.sqlite") as connection:
                connection.execute(
                    "DELETE FROM NVTX_EVENTS WHERE text=?", (CASE + "/setup",)
                )
            with patch("nsys_report.subprocess.run") as export:
                actual = summarize_profile(directory, {CASE: 2})
            command = export.call_args.args[0]
            self.assertEqual(command[:2], ["nsys", "export"])
            self.assertIn("--type=sqlite", command)
            self.assertEqual(actual["cases"], expected)
            self.assertEqual(
                json.loads((directory / "timings.json").read_text()),
                json.loads(json.dumps(actual)),
            )

    def test_incomplete_capture_is_rejected_before_timing_publication(self):
        for failure in ("iterations", "case", "kernels"):
            with (
                self.subTest(failure=failure),
                tempfile.TemporaryDirectory() as temporary,
            ):
                directory = Path(temporary)
                (directory / "tgv.nsys-rep").touch()
                database = directory / "tgv.sqlite"
                capture_fixture(database)
                with sqlite3.connect(database) as connection:
                    if failure == "kernels":
                        connection.execute("DELETE FROM CUPTI_ACTIVITY_KIND_KERNEL")
                cases = (
                    {CASE + "/unexpected": 2}
                    if failure == "case"
                    else {CASE: 3 if failure == "iterations" else 2}
                )
                with patch("nsys_report.subprocess.run"), self.assertRaises(ValueError):
                    summarize_profile(directory, cases)
                self.assertFalse((directory / "timings.json").exists())


class HotKernelSelection(unittest.TestCase):
    def plan(self):
        with tempfile.TemporaryDirectory() as temporary:
            return capture_fixture(Path(temporary) / "capture.sqlite")[CASE]

    def test_hot_ranking_uses_root_cumulative_time_without_counting_nested_ranges(self):
        plan = self.plan()
        root = next(
            region
            for region in plan["regions"]
            if region["name"] == CASE + "/iteration/solver"
        )
        library = next(
            kernel for kernel in root["kernels"] if kernel["label"] == "library_probe"
        )
        library["total_ns"] = 30
        for region in plan["regions"]:
            if region is not root:
                for kernel in region["kernels"]:
                    kernel["total_ns"] = 10**9
        selected = hottest_kernels(CASE, plan, 1)
        self.assertEqual(selected[0]["label"], "similie_probe")
        self.assertEqual(selected[0]["invocation"], 1)
        selected = hottest_kernels(CASE, plan, 20)
        self.assertEqual(len(selected), 2)
        self.assertEqual(selected[1]["label"], "library_probe")
        self.assertEqual(selected[1]["invocation"], 3)
        groups = hot_groups(plan, selected)
        self.assertEqual(
            groups, [dict(symbols=[SYMBOL], invocations=[1, 3], launches=2)]
        )
        self.assertEqual(hottest_kernels(CASE, plan, 0), [])

    def test_large_hot_filter_stays_bounded_and_keeps_every_requested_sample(self):
        selected = [
            dict(symbol=f"_Zkernel_{index}", invocation=index + 1)
            for index in range(20)
        ]
        plan = dict(kernel_invocations={kernel["symbol"]: 30 for kernel in selected})
        groups = hot_groups(plan, selected)
        self.assertTrue(all(group["launches"] <= 32 for group in groups))
        captured = {
            (symbol, index)
            for group in groups
            for symbol in group["symbols"]
            for index in group["invocations"]
        }
        self.assertTrue(
            {(kernel["symbol"], kernel["invocation"]) for kernel in selected}
            <= captured
        )

    def test_detailed_merge_preserves_core_counters_and_does_not_reuse_another_invocation(
        self,
    ):
        plan = self.plan()
        selected = hottest_kernels(CASE, plan, 2)
        samples = [
            dict(
                region=region,
                label=label,
                symbol=symbol,
                metrics=dict.fromkeys(CORE_METRICS, 42),
                rules=[],
                replay_passes=1,
            )
            for region, label, symbol in plan["targets"]
        ]
        detailed = [
            dict(row, metrics=dict.fromkeys(METRICS, 90), replay_passes=8)
            for row in samples
        ]
        merge_hot_samples(plan, samples, detailed, selected)
        indexed = {row["region"] + "/" + row["label"]: row for row in samples}
        hot = indexed[CASE + "/iteration/solver/similie_probe"]
        self.assertEqual(hot["metrics"]["SM (%)"], 90)
        self.assertEqual(hot["metrics"]["DRAM (%)"], 42)
        self.assertEqual(hot["replay_passes"], 1)
        self.assertEqual(hot["detailed_replay_passes"], 8)
        self.assertNotIn(
            "SM (%)", indexed[CASE + "/iteration/solver/B/similie_probe"]["metrics"]
        )
        with self.assertRaisesRegex(ValueError, "Missing detailed results"):
            merge_hot_samples(plan, samples, [], selected)

    def test_hybrid_collects_core_then_only_selected_hot_samples(self):
        plan = self.plan()
        base = [
            dict(
                region=region,
                label=label,
                symbol=symbol,
                metrics=dict.fromkeys(CORE_METRICS, 42),
                rules=[],
                replay_passes=1,
            )
            for region, label, symbol in plan["targets"]
        ]
        detailed = [
            dict(row, metrics=dict.fromkeys(METRICS, 90), replay_passes=8)
            for row in base
        ]
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary)
            (output / "performance/nsys").mkdir(parents=True)
            (output / "performance/nsys/timings.json").write_text(
                json.dumps(dict(cases={CASE: plan}))
            )
            with (
                patch("nsight_report.profiling_environment", return_value={}),
                patch(
                    "nsight_report.case_specs", return_value=[(CASE, "first", 64, ())]
                ),
                patch(
                    "nsight_report.capture_groups", side_effect=[base, detailed]
                ) as capture,
            ):
                profile_cases(
                    Path("binary"),
                    output,
                    "incompressible",
                    "ideal",
                    "hd",
                    hot_kernels=1,
                    detail="hybrid",
                )
            self.assertEqual(
                [call.args[10] for call in capture.call_args_list], ["core", "full"]
            )
            result = json.loads((output / "ncu/results.json").read_text())
            self.assertEqual(result["detail"], "hybrid")
            self.assertEqual(len(result["hot_kernels"][CASE]), 1)
            self.assertEqual(result["errors"], [])

    def test_default_profiles_full_metrics_at_n64(self):
        self.check_default_metrics(64, "full")

    def test_default_profiles_launch_metadata_at_n128(self):
        self.check_default_metrics(128, "launch")

    def check_default_metrics(self, n, expected_detail):
        case = CASE.replace("N=64", f"N={n}")
        plan = self.plan()

        def replace_case(value):
            if isinstance(value, str):
                return value.replace(CASE, case)
            if isinstance(value, list):
                return [replace_case(item) for item in value]
            if isinstance(value, dict):
                return {key: replace_case(item) for key, item in value.items()}
            return value

        plan = replace_case(plan)
        base = [
            dict(
                region=region,
                label=label,
                symbol=symbol,
                metrics=dict.fromkeys(
                    {**METRICS, **CORE_METRICS}
                    if expected_detail == "full"
                    else {
                        key: value
                        for key, value in LAUNCH_METRICS.items()
                        if key != "Theoretical occupancy (%)"
                    },
                    42,
                ),
                rules=[],
                replay_passes=1,
            )
            for region, label, symbol in plan["targets"]
        ]
        if n >= 128:
            plan["launch_samples"] = [
                dict(sample, source="nsys", replay_passes=None) for sample in base
            ]
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary)
            (output / "performance/nsys").mkdir(parents=True)
            (output / "performance/nsys/timings.json").write_text(
                json.dumps(dict(cases={case: plan}))
            )
            with (
                patch("nsight_report.profiling_environment", return_value={}),
                patch(
                    "nsight_report.case_specs",
                    return_value=[(case, "only", n, ())],
                ),
                patch("nsight_report.capture_groups", return_value=base) as capture,
            ):
                profile_cases(
                    Path("binary"),
                    output,
                    "incompressible",
                    "ideal",
                    "hd",
                    hot_kernels=1,
                )
            if n >= 128:
                capture.assert_not_called()
                for sample in json.loads((output / "ncu/results.json").read_text())[
                    "cases"
                ][case]:
                    self.assertEqual(sample["source"], "nsys")
                    self.assertNotIn("Theoretical occupancy (%)", sample["metrics"])
            else:
                self.assertEqual(capture.call_count, 1)
                self.assertEqual(capture.call_args.args[10], expected_detail)
            result = json.loads((output / "ncu/results.json").read_text())
            self.assertEqual(result["errors"], [])
            self.assertEqual(result["hot_kernels"], {})
            if n >= 128:
                self.assertIn("launch metadata only", result["hot_kernel_skips"][case])
            else:
                self.assertEqual(result["hot_kernel_skips"], {})
            self.assertEqual(result["detail"], "full")


class IterationAttribution(unittest.TestCase):
    def test_systems_launch_metadata_uses_the_first_sample_of_each_region(self):
        with tempfile.TemporaryDirectory() as temporary:
            database = Path(temporary) / "tgv.sqlite"
            capture_fixture(database)
            columns = {
                "registersPerThread": 47,
                "staticSharedMemory": 64,
                "dynamicSharedMemory": 128,
                "gridX": 2,
                "gridY": 3,
                "gridZ": 4,
                "blockX": 8,
                "blockY": 4,
                "blockZ": 2,
            }
            with sqlite3.connect(database) as connection:
                for name, value in columns.items():
                    connection.execute(
                        f"ALTER TABLE CUPTI_ACTIVITY_KIND_KERNEL ADD COLUMN {name} INTEGER DEFAULT {value}"
                    )
            plan = iteration_profiles(database)[CASE]
            samples = plan["launch_samples"]
            self.assertEqual(
                {
                    (sample["region"], sample["label"], sample["symbol"])
                    for sample in samples
                },
                set(map(tuple, plan["targets"])),
            )
            self.assertTrue(samples)
            for sample in samples:
                self.assertEqual(sample["source"], "nsys")
                self.assertEqual(
                    sample["metrics"],
                    {
                        "Registers/thread": 47,
                        "Threads/block": 64,
                        "Blocks/grid": 24,
                        "Static shared memory/block (bytes)": 64,
                        "Dynamic shared memory/block (bytes)": 128,
                    },
                )
                self.assertIsNone(sample["replay_passes"])

    def test_later_api_with_same_correlation_does_not_steal_earlier_kernels(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            database = directory / "tgv.sqlite"
            expected = capture_fixture(database)
            (directory / "tgv.nsys-rep").touch()
            with sqlite3.connect(database) as connection:
                connection.executescript("""
                    CREATE TABLE CUPTI_ACTIVITY_KIND_DRIVER AS
                    SELECT start+10000 AS start, end+10000 AS end,
                           globalTid, correlationId
                    FROM CUPTI_ACTIVITY_KIND_RUNTIME;
                """)
            with patch("nsys_report.subprocess.run"):
                actual = summarize_profile(directory, {CASE: 2})
            self.assertEqual(actual["cases"], expected)

    def test_reused_correlations_retain_both_sets_of_gpu_activities(self):
        with tempfile.TemporaryDirectory() as temporary:
            database = Path(temporary) / "capture.sqlite"
            expected = capture_fixture(database)[CASE]
            with sqlite3.connect(database) as connection:
                connection.executescript("""
                    INSERT INTO NVTX_EVENTS
                    SELECT start+10000, end+10000, eventType, text,
                           globalTid, textId, domainId
                    FROM NVTX_EVENTS;
                    CREATE TABLE CUPTI_ACTIVITY_KIND_DRIVER AS
                    SELECT start+10000 AS start, end+10000 AS end,
                           globalTid, correlationId
                    FROM CUPTI_ACTIVITY_KIND_RUNTIME;
                    INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL
                    SELECT start+10000, end+10000, deviceId, correlationId,
                           globalPid, mangledName, demangledName
                    FROM CUPTI_ACTIVITY_KIND_KERNEL;
                """)
            actual = iteration_profiles(database)[CASE]
            self.assertEqual(
                actual["sample_invocations"], expected["sample_invocations"]
            )
            self.assertEqual(
                actual["kernel_invocations"], expected["kernel_invocations"]
            )
            for before, after in zip(
                expected["regions"], actual["regions"], strict=True
            ):
                self.assertEqual(after["name"], before["name"])
                for field in (
                    "calls",
                    "host_ns",
                    "gpu_ns",
                    "others_ns",
                    "others_host_ns",
                ):
                    self.assertEqual(after[field], 2 * before[field])
                for first, second in zip(
                    before["kernels"], after["kernels"], strict=True
                ):
                    self.assertEqual(second["symbol"], first["symbol"])
                    self.assertEqual(second["calls"], 2 * first["calls"])
                    self.assertEqual(second["total_ns"], 2 * first["total_ns"])

    def test_diagnostics_distinguish_failed_attribution_stages(self):
        for failure in (None, "correlation", "thread", "symbol"):
            with (
                self.subTest(failure=failure),
                tempfile.TemporaryDirectory() as temporary,
            ):
                path = Path(temporary) / "capture.sqlite"
                capture_fixture(path)
                with sqlite3.connect(path) as connection:
                    if failure == "correlation":
                        connection.execute("DELETE FROM CUPTI_ACTIVITY_KIND_RUNTIME")
                    elif failure == "thread":
                        connection.execute(
                            "UPDATE CUPTI_ACTIVITY_KIND_RUNTIME SET globalTid=globalTid+1"
                        )
                    elif failure == "symbol":
                        connection.execute("DELETE FROM StringIds")
                diagnostics = {}
                iteration_profiles(path, diagnostics)
                self.assertEqual(
                    diagnostics["correlated_activities"],
                    0 if failure == "correlation" else 7,
                )
                self.assertEqual(
                    diagnostics["unknown_thread"], 7 if failure == "thread" else 0
                )
                self.assertEqual(
                    diagnostics["outside_iteration"],
                    0 if failure in ("correlation", "thread") else 1,
                )
                self.assertEqual(
                    diagnostics["attributed_kernels"], 6 if failure is None else 0
                )

    def test_library_and_unlabelled_kernels_join_compute_metrics(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "capture.sqlite"
            capture_fixture(path)
            with sqlite3.connect(path) as connection:
                connection.executescript("""
                    INSERT INTO StringIds VALUES(3,'generic_kernel');
                    ALTER TABLE CUPTI_ACTIVITY_KIND_KERNEL ADD COLUMN shortName INTEGER;
                    UPDATE CUPTI_ACTIVITY_KIND_KERNEL SET shortName=3;
                """)
                connection.execute(
                    "INSERT INTO CUPTI_ACTIVITY_KIND_RUNTIME VALUES(175,176,?,100)",
                    ((1 << 24) + 7,),
                )
                connection.execute(
                    "INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES(1025,1030,0,100,?,1,2,3)",
                    (1 << 24,),
                )
            profile = iteration_profiles(path)[CASE]

        def action(stack):
            domain = SimpleNamespace(
                name=lambda: "<default domain>", push_pop_ranges=lambda: stack
            )
            state = SimpleNamespace(domains=lambda: (0,), domain_by_id=lambda _: domain)
            values = {
                METRICS[key]: value
                for key, value in (("L1/TEX (%)", 11), ("L2 (%)", 22), ("DRAM (%)", 33))
            }

            def metric(name):
                if name not in values:
                    return None
                return SimpleNamespace(
                    has_value=lambda: True, as_double=lambda: values[name]
                )

            return SimpleNamespace(
                name=lambda _: SYMBOL,
                nvtx_state=lambda: state,
                metric_by_name=metric,
                rule_results=lambda: (),
            )

        actions = [
            action(stack)
            for stack in (
                (CASE + "/setup", "library_probe"),
                (
                    CASE + "/iteration",
                    CASE + "/iteration/solver",
                    CASE + "/iteration/solver/A",
                ),
                (
                    CASE + "/iteration",
                    CASE + "/iteration/solver",
                    CASE + "/iteration/solver/A",
                    "library_probe",
                ),
            )
        ]
        section = SimpleNamespace(
            num_actions=lambda: len(actions), action_by_idx=lambda i: actions[i]
        )
        report = SimpleNamespace(num_ranges=lambda: 1, range_by_idx=lambda _: section)
        api = SimpleNamespace(
            load_report=lambda _: report, IAction=SimpleNamespace(NameBase_MANGLED=1)
        )
        samples = read_compute_report(Path("unused"), api, expected_launches=2)
        self.assertEqual(len(samples), 4)
        launches = read_compute_report(
            Path("unused"), api, expected_launches=2, preserve_launches=True
        )
        self.assertEqual(len(launches), 4)
        self.assertEqual({sample["action_index"] for sample in launches}, {1, 2})
        rows = list(combined_rows(CASE, profile, samples))
        direct = next(
            row
            for row in rows
            if row["kind"] == "kernel"
            and row["label"] == ""
            and row["region"].endswith("/A")
        )
        library = next(
            row
            for row in rows
            if row["kind"] == "kernel"
            and row["label"] == "library_probe"
            and row["region"].endswith("/A")
        )
        self.assertEqual(direct["display_label"], "generic_kernel")
        self.assertEqual(direct["calls"], 1)
        self.assertEqual(direct["total_ns"], 5)
        self.assertEqual(library["display_label"], "generic_kernel (library_probe)")
        for row in (direct, library):
            self.assertEqual(
                [row["metrics"][key] for key in ("L1/TEX (%)", "L2 (%)", "DRAM (%)")],
                [11, 22, 33],
            )
        self.assertEqual(
            profile["sample_groups"], [dict(symbols=[SYMBOL], invocations=[1, 3, 4, 5])]
        )

    def test_repeated_launches_in_one_nvtx_range_are_sampled_only_once(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "capture.sqlite"
            capture_fixture(path)
            with sqlite3.connect(path) as connection:
                connection.execute("INSERT INTO StringIds VALUES(3,'_Zother_kernel')")
                for correlation, host, symbol in ((100, 126, 1), (101, 127, 3)):
                    connection.execute(
                        "INSERT INTO CUPTI_ACTIVITY_KIND_RUNTIME VALUES(?,?,?,?)",
                        (host, host + 1, (1 << 24) + 7, correlation),
                    )
                    connection.execute(
                        "INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES(1002,1008,0,?,?,?,2)",
                        (correlation, 1 << 24, symbol),
                    )
            profile = iteration_profiles(path)[CASE]
            self.assertEqual(profile["sample_ranges"], [1])
            groups = {
                tuple(group["invocations"]): group["symbols"]
                for group in profile["sample_groups"]
            }
            # Every first-iteration call advances the symbol's counter.
            # Repeats stay unselected; the library and sibling B retain
            # their first samples. Setup never advances these counters.
            self.assertEqual(groups, {(1,): ["_Zother_kernel"], (1, 4, 5): [SYMBOL]})
            self.assertEqual(
                profile["kernel_invocations"], {SYMBOL: 5, "_Zother_kernel": 1}
            )
            group = dict(symbols=[SYMBOL], invocations=[1, 4, 5])
            command = compute_command(
                Path("binary"),
                Path(temporary),
                CASE,
                64,
                (),
                "incompressible",
                "ideal",
                "ehd",
                profile["sample_ranges"],
                group,
            )
            self.assertIn(f"--kernel-id=::regex:^({SYMBOL})$:^(1|4|5)$", command)
            self.assertIn("--range-filter=::^(1)$", command)
            self.assertIn(
                "--nvtx-include=regex:^TaylorGreen\\/N=64\\/constant\\-1\\-strong\\-formulation\\+default\\/iteration\\/solver$/",
                command,
            )
            self.assertIn("--launch-count=3", command)
            self.assertIn("--kill=yes", command)
            self.assertIn("--replay-mode=kernel", command)
            self.assertFalse(
                any(option.startswith("--app-replay-mode") for option in command)
            )
            self.assertIn("--cache-control=none", command)
            self.assertIn("--import-sass=no", command)
            self.assertIn(
                "--metrics=" + ",".join(CORE_METRICS.values()),
                command,
            )
            self.assertNotIn("--section=SpeedOfLight", command)
            self.assertIn("--section=LaunchStats", command)
            self.assertIn("--section=Occupancy", command)
            self.assertIn("--apply-rules=yes", command)
            full = compute_command(
                Path("binary"),
                Path(temporary),
                CASE,
                64,
                (),
                "incompressible",
                "ideal",
                "ehd",
                profile["sample_ranges"],
                group,
                detail="full",
            )
            self.assertIn("--section=SpeedOfLight", full)
            self.assertIn("--section=Occupancy", full)
            self.assertIn("--cache-control=all", full)
            self.assertIn(
                "--metrics=" + ",".join({**METRICS, **CORE_METRICS}.values()), full
            )

    def test_library_launch_nested_in_similie_scope_is_reported_separately(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "capture.sqlite"
            capture_fixture(path)
            with sqlite3.connect(path) as connection:
                connection.execute(
                    "INSERT INTO NVTX_EVENTS VALUES(175,195,59,'similie_outer',?,NULL,0)",
                    ((1 << 24) + 7,),
                )
            profile = iteration_profiles(path)[CASE]
            region = next(
                row for row in profile["regions"] if row["name"].endswith("/A")
            )
            self.assertEqual(region["kernels"][0]["calls"], 3)
            self.assertEqual(len(region["kernels"]), 2)
            self.assertEqual(region["kernels"][1]["label"], "library_probe")
            self.assertEqual(region["others_ns"], 0)
            self.assertEqual(profile["sample_ranges"], [1])

    def test_same_label_keeps_different_kernel_specializations(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "capture.sqlite"
            capture_fixture(path)
            with sqlite3.connect(path) as connection:
                connection.execute(
                    "INSERT INTO StringIds VALUES(3,'_Zother_specialization')"
                )
                connection.execute(
                    "UPDATE CUPTI_ACTIVITY_KIND_KERNEL SET mangledName=3 WHERE correlationId=3"
                )
            profile = iteration_profiles(path)[CASE]
            region = next(
                row for row in profile["regions"] if row["name"].endswith("/A")
            )
            self.assertEqual(len(region["kernels"]), 3)
            self.assertEqual(profile["sample_ranges"], [1])

    def test_setup_library_calls_and_overlap_do_not_corrupt_region_timings(self):
        with tempfile.TemporaryDirectory() as temporary:
            profiles = capture_fixture(Path(temporary) / "capture.sqlite")
        profile = profiles[CASE]
        self.assertEqual(profile["sample_ranges"], [1])
        self.assertEqual(len(profile["targets"]), 5)
        regions = {region["name"]: region for region in profile["regions"]}
        self.assertEqual(
            set(regions),
            {
                CASE + "/iteration",
                CASE + "/iteration/solver",
                CASE + "/iteration/solver/A",
                CASE + "/iteration/solver/B",
            },
        )
        root = regions[CASE + "/iteration"]
        self.assertEqual(root["calls"], 2)
        self.assertEqual(root["host_ns"], 600)
        self.assertEqual(root["gpu_ns"], 70)
        self.assertEqual(root["others_ns"], 15)
        self.assertEqual(root["others_host_ns"], 600)
        self.assertEqual(root["kernels"][0]["calls"], 5)
        a = regions[CASE + "/iteration/solver/A"]
        self.assertEqual(a["others_ns"], 0)
        self.assertEqual(a["gpu_ns"], 35)
        self.assertEqual(
            a["kernels"],
            [
                dict(
                    label="similie_probe",
                    symbol=SYMBOL,
                    name="void Kokkos::generic_kernel()",
                    calls=3,
                    total_ns=30,
                ),
                dict(
                    label="library_probe",
                    symbol=SYMBOL,
                    name="void Kokkos::generic_kernel()",
                    calls=1,
                    total_ns=10,
                ),
            ],
        )

    def test_same_symbol_keeps_distinct_compute_samples_in_sibling_regions(self):
        def action(region, value):
            domain = SimpleNamespace(
                name=lambda: "<default domain>",
                push_pop_ranges=lambda: (
                    CASE + "/iteration",
                    CASE + "/iteration/solver",
                    region,
                    "similie_probe",
                ),
            )
            state = SimpleNamespace(domains=lambda: (0,), domain_by_id=lambda _: domain)

            def metric(name):
                number = float("nan") if "registers" in name else value
                return SimpleNamespace(has_value=lambda: True, as_double=lambda: number)

            return SimpleNamespace(
                name=lambda _: SYMBOL,
                nvtx_state=lambda: state,
                metric_by_name=metric,
                rule_results=lambda: (),
            )

        actions = [
            action(CASE + "/iteration/solver/A", 10),
            action(CASE + "/iteration/solver/B", 90),
            action(CASE + "/iteration/solver/A", 30),
        ]
        section = SimpleNamespace(
            num_actions=lambda: len(actions), action_by_idx=lambda index: actions[index]
        )
        report = SimpleNamespace(num_ranges=lambda: 1, range_by_idx=lambda _: section)
        api = SimpleNamespace(
            load_report=lambda _: report, IAction=SimpleNamespace(NameBase_MANGLED=1)
        )
        samples = read_compute_report(Path("unused"), api)
        with self.assertRaisesRegex(ValueError, "captured 3 launches; expected 2"):
            read_compute_report(Path("unused"), api, expected_launches=2)
        by_region = {sample["region"]: sample for sample in samples}
        self.assertEqual(len(by_region), 3)
        self.assertEqual(by_region[CASE + "/iteration/solver"]["metrics"]["SM (%)"], 10)
        self.assertEqual(
            by_region[CASE + "/iteration/solver/A"]["metrics"]["SM (%)"], 10
        )
        self.assertEqual(
            by_region[CASE + "/iteration/solver/B"]["metrics"]["SM (%)"], 90
        )
        self.assertIsNone(
            by_region[CASE + "/iteration/solver/A"]["metrics"]["Registers/thread"]
        )


class CombinedReport(unittest.TestCase):
    def test_nvtx_ranges_are_sorted_by_gpu_duration(self):
        with tempfile.TemporaryDirectory() as temporary:
            plan = capture_fixture(Path(temporary) / "capture.sqlite")[CASE]
        for region, duration in zip(plan["regions"], (10, 100, 50, 20), strict=True):
            region["gpu_ns"] = duration
        rows = list(combined_rows(CASE, plan, []))
        self.assertEqual(
            [row["total_ns"] for row in rows if row["kind"] == "region"],
            [100, 50, 20, 10],
        )

    def test_summary_keeps_every_case_under_github_limit_when_detail_is_large(self):
        profiles, samples = {}, {}
        for case, _, _, _ in case_specs():
            region = case + "/iteration/solver"
            profiles[case] = dict(
                regions=[
                    dict(
                        name=region,
                        calls=1,
                        host_ns=100,
                        gpu_ns=100,
                        others_ns=0,
                        others_host_ns=0,
                        kernels=[
                            dict(
                                label="",
                                symbol=SYMBOL,
                                name="x" * 90000,
                                calls=1,
                                total_ns=100,
                            )
                        ],
                    )
                ]
            )
            samples[case] = [
                dict(
                    region=region,
                    label="",
                    symbol=SYMBOL,
                    metrics=dict.fromkeys({**METRICS, **CORE_METRICS}, 42),
                    rules=[],
                )
            ]
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary)
            (output / "performance/nsys").mkdir(parents=True)
            (output / "ncu").mkdir()
            (output / "performance/nsys/timings.json").write_text(
                json.dumps(dict(cases=profiles))
            )
            (output / "ncu/results.json").write_text(
                json.dumps(
                    dict(
                        detail="hybrid",
                        cases=samples,
                        errors=[],
                        hot_kernel_skips={CASE: "multipass replay skipped"},
                    )
                )
            )
            self.assertEqual(write_combined_report(output), [])
            self.assertGreater(
                (output / "nsight/report.md").stat().st_size, 1024 * 1024
            )
            summary = (output / "nsight/summary.md").read_text()
            self.assertLess(len(summary.encode()), 1024 * 1024)
            self.assertNotIn("Red/bold marks", summary)
            self.assertNotIn("Detailed profiling skipped", summary)
            self.assertIn(
                "Detailed profiling skipped",
                (output / "nsight/report.md").read_text(),
            )
            self.assertEqual(summary.count("\n## "), len(profiles))
            self.assertIn("\n\n\n## ", summary)
            for case, _, _, _ in case_specs():
                self.assertIn(case.removeprefix("TaylorGreen/"), summary)

    def test_core_reader_requires_one_pass_and_complete_metrics(self):
        values = {name: 2.0 for name in CORE_METRICS.values()}
        values["profiler__replayer_passes"] = 1.0

        def metric(name):
            return (
                SimpleNamespace(has_value=lambda: True, as_double=lambda: values[name])
                if name in values
                else None
            )

        domain = SimpleNamespace(
            name=lambda: "<default domain>",
            push_pop_ranges=lambda: [CASE + "/iteration", CASE + "/iteration/solver"],
        )
        state = SimpleNamespace(domains=lambda: [0], domain_by_id=lambda _: domain)
        action = SimpleNamespace(
            name=lambda _: SYMBOL,
            nvtx_state=lambda: state,
            metric_by_name=metric,
            rule_results=lambda: [],
        )
        section = SimpleNamespace(num_actions=lambda: 1, action_by_idx=lambda _: action)
        report = SimpleNamespace(num_ranges=lambda: 1, range_by_idx=lambda _: section)
        api = SimpleNamespace(
            load_report=lambda _: report, IAction=SimpleNamespace(NameBase_MANGLED=1)
        )
        rows = read_compute_report(Path("report"), api, 1, detail="core")
        self.assertEqual(rows[0]["replay_passes"], 1)
        self.assertEqual(set(rows[0]["metrics"]), set(CORE_METRICS))
        values["profiler__replayer_passes"] = 8
        with self.assertRaisesRegex(ValueError, "requires one pass"):
            read_compute_report(Path("report"), api, 1, detail="core")
        values["profiler__replayer_passes"] = 1
        del values[CORE_METRICS["SM active (%)"]]
        with self.assertRaisesRegex(ValueError, "Missing core metric"):
            read_compute_report(Path("report"), api, 1, detail="core")

    def test_launch_reader_accepts_no_counter_pass_and_requires_metadata(self):
        values = dict.fromkeys(LAUNCH_METRICS.values(), 2.0)
        domain = SimpleNamespace(
            name=lambda: "<default domain>",
            push_pop_ranges=lambda: [CASE + "/iteration", CASE + "/iteration/solver"],
        )
        action = SimpleNamespace(
            name=lambda _: SYMBOL,
            nvtx_state=lambda: SimpleNamespace(
                domains=lambda: [0], domain_by_id=lambda _: domain
            ),
            metric_by_name=lambda name: (
                SimpleNamespace(has_value=lambda: True, as_double=lambda: values[name])
                if name in values
                else None
            ),
            rule_results=lambda: [],
        )
        section = SimpleNamespace(num_actions=lambda: 1, action_by_idx=lambda _: action)
        report = SimpleNamespace(num_ranges=lambda: 1, range_by_idx=lambda _: section)
        api = SimpleNamespace(
            load_report=lambda _: report, IAction=SimpleNamespace(NameBase_MANGLED=1)
        )
        rows = read_compute_report(Path("report"), api, 1, detail="launch")
        self.assertEqual(set(rows[0]["metrics"]), set(LAUNCH_METRICS))
        self.assertIsNone(rows[0]["replay_passes"])
        values["profiler__replayer_passes"] = 0.0
        self.assertEqual(
            read_compute_report(Path("report"), api, 1, detail="launch")[0][
                "replay_passes"
            ],
            0,
        )
        values["profiler__replayer_passes"] = 2.0
        with self.assertRaisesRegex(ValueError, "unexpectedly required replay"):
            read_compute_report(Path("report"), api, 1, detail="launch")
        values["profiler__replayer_passes"] = 0.0
        del values[LAUNCH_METRICS["Registers/thread"]]
        with self.assertRaisesRegex(ValueError, "Missing launch metric"):
            read_compute_report(Path("report"), api, 1, detail="launch")

    def test_launch_command_does_not_select_hardware_sections(self):
        command = compute_command(
            Path("binary"),
            Path("output"),
            CASE,
            128,
            (),
            "incompressible",
            "ideal",
            "hd",
            [1],
            dict(symbols=[SYMBOL], invocations=[1]),
            detail="launch",
        )
        self.assertFalse(any(value.startswith("--section=") for value in command))
        self.assertIn("--metrics=" + ",".join(LAUNCH_METRICS.values()), command)
        self.assertIn("--apply-rules=no", command)
        self.assertIn("--cache-control=none", command)

    def test_core_report_labels_activity_and_normalized_cache_bandwidth(
        self,
    ):
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary)
            profiles = capture_fixture(output / "capture.sqlite")
            samples = [
                dict(
                    region=region["name"],
                    label=kernel["label"],
                    symbol=kernel["symbol"],
                    metrics={name: 42 for name in CORE_METRICS},
                    rules=[],
                )
                for region in profiles[CASE]["regions"]
                for kernel in region["kernels"]
            ]
            (output / "performance/nsys").mkdir(parents=True)
            (output / "ncu").mkdir()
            (output / "performance/nsys/timings.json").write_text(
                json.dumps(dict(cases=profiles))
            )
            (output / "ncu/results.json").write_text(
                json.dumps(dict(detail="core", cases={CASE: samples}, errors=[]))
            )
            self.assertEqual(write_combined_report(output), [])
            report = (output / "nsight/report.md").read_text()
            self.assertIn("SM active (%)", report)
            self.assertIn("L1/TEX BW (%)", report)
            self.assertNotIn("| SM SOL (%) |", report)
            self.assertIn("| 42 | 42 | 42 | 42 |", report)
            with (output / "nsight/report.csv").open() as source:
                row = next(
                    row for row in csv.DictReader(source) if row["kind"] == "kernel"
                )
            self.assertEqual(float(row["L1/TEX bandwidth (%)"]), 42)

    def test_saturated_units_and_native_priority_metrics_are_highlighted(self):
        self.assertEqual(limiting_metrics({}), {})
        self.assertEqual(limiting_metrics({"SM (%)": 40, "DRAM (%)": 70}), {})
        self.assertEqual(
            limiting_metrics(
                {"SM (%)": 35, "L1/TEX (%)": 96, "L2 (%)": 85, "DRAM (%)": 93}
            ),
            {"L1/TEX (%)": 31, "L2 (%)": 31, "DRAM (%)": 31},
        )
        self.assertEqual(
            limiting_metrics({"SM (%)": 98, "DRAM (%)": 90}),
            {"SM (%)": 31, "DRAM (%)": 31},
        )
        self.assertEqual(
            limiting_metrics({"SM (%)": 90, "L2 (%)": 95, "DRAM (%)": None}),
            {"SM (%)": 31, "L2 (%)": 31},
        )
        self.assertEqual(
            limiting_metrics({"Achieved occupancy (%)": 20, "SM (%)": 84}), {}
        )
        self.assertEqual(limiting_metrics({"SM active (%)": 100}), {})
        self.assertEqual(
            limiting_metrics(
                {"L1/TEX bandwidth (%)": 90, "L2 bandwidth (%)": 95, "DRAM (%)": 50}
            ),
            {"L1/TEX bandwidth (%)": 31, "L2 bandwidth (%)": 31},
        )
        self.assertEqual(
            limiting_metrics(
                {"Registers/thread": 96},
                [
                    dict(
                        focus_metrics=[
                            dict(name="launch__registers_per_thread", severity=2)
                        ]
                    )
                ],
            ),
            {"Registers/thread": 31},
        )

    def test_near_peak_compute_sol_is_green(self):
        row = {"metrics": {"SM (%)": 90}, "rules": []}
        cells, ansi = metric_cells(row, {"Compute SOL (%)": "SM (%)"})
        self.assertEqual(cells, ["**90**"])
        self.assertEqual(ansi, ["\x1b[1;32m90\x1b[0m"])

    def test_tables_use_systems_timings_and_region_specific_compute_metrics(self):
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary)
            template = capture_fixture(output / "capture.sqlite")[CASE]
            profiles = {}
            samples = {}
            for case, _, _, _ in case_specs():
                profile = copy.deepcopy(template)
                for region in profile["regions"]:
                    region["name"] = region["name"].replace(CASE, case)
                    region["kernels"].reverse()
                profiles[case] = profile
                samples[case] = [
                    dict(
                        region=region["name"],
                        label=kernel["label"],
                        symbol=kernel["symbol"],
                        metrics={
                            label: 90 if region["name"].endswith("/B") else 10
                            for label in METRICS
                        },
                        rules=[
                            dict(
                                name="Bottleneck",
                                section="SpeedOfLight",
                                title="Latency",
                                message="Long diagnostic detail that belongs only in artifacts.",
                            ),
                            dict(
                                name="Occupancy",
                                section="Occupancy",
                                title="Occupancy analysis",
                                message="The original Nsight rule explanation.",
                            ),
                        ],
                    )
                    for region in profile["regions"]
                    for kernel in region["kernels"]
                ]
            (output / "performance/nsys").mkdir(parents=True)
            (output / "ncu").mkdir()
            (output / "performance/nsys/timings.json").write_text(
                json.dumps(dict(cases=profiles))
            )
            (output / "ncu/results.json").write_text(
                json.dumps(dict(cases=samples, errors=[]))
            )
            self.assertEqual(write_combined_report(output), [])
            report = (output / "nsight/report.md").read_text()
            ansi = (output / "nsight/report.ansi").read_text()
            self.assertNotIn("\x1b", report)
            self.assertIn("**90**", report)
            self.assertIn("\x1b[1;31m90\x1b[0m", ansi)
            self.assertNotIn("**90**", ansi)
            self.assertEqual(
                report.count(
                    "| Region | Kernel | GPU total (ms) | Calls | Mean kernel (µs) |"
                ),
                len(profiles),
            )
            self.assertNotIn("NVTX (ms)", report)
            self.assertEqual(report.count("|  | similie_probe |"), len(profiles) * 4)
            self.assertEqual(report.count("|  | Others |"), len(profiles) * 4)
            self.assertNotIn("similie_setup", report)
            self.assertEqual(
                report.count("|  | void Kokkos::generic_kernel() (library_probe) |"),
                len(profiles) * 3,
            )
            for column in ("L1/TEX SOL (%)", "L2 SOL (%)", "DRAM SOL (%)"):
                self.assertIn(column, report)
            self.assertNotIn("Mem SOL (%)", report)
            self.assertNotIn(SYMBOL, report)
            self.assertIn("Latency: Long diagnostic detail", report)
            self.assertIn(
                "Occupancy analysis: The original Nsight rule explanation.", report
            )
            self.assertIn("<br>", report)
            self.assertIn("|  |  |  |  |  |  |  |  |  |", report)
            records = json.loads((output / "nsight/report.json").read_text())["rows"]
            for region in profiles[CASE]["regions"]:
                durations = [
                    row["total_ns"]
                    for row in records
                    if row["case"] == CASE
                    and row["region"] == region["name"]
                    and row["kind"] == "kernel"
                ]
                self.assertEqual(durations, sorted(durations, reverse=True))
            kernels = {
                row["region"]: row
                for row in records
                if row["case"] == CASE
                and row["kind"] == "kernel"
                and row["label"] == "similie_probe"
            }
            self.assertEqual(kernels[CASE + "/iteration/solver/A"]["calls"], 3)
            self.assertEqual(kernels[CASE + "/iteration/solver/A"]["mean_ns"], 10)
            self.assertEqual(kernels[CASE + "/iteration/solver/A"]["total_ns"], 30)
            self.assertEqual(
                kernels[CASE + "/iteration/solver/A"]["metrics"]["SM (%)"], 10
            )
            self.assertEqual(
                kernels[CASE + "/iteration/solver/B"]["metrics"]["SM (%)"], 90
            )
            self.assertIn(
                "Long diagnostic detail",
                kernels[CASE + "/iteration/solver/A"]["rules"][0]["message"],
            )
            with (output / "nsight/report.csv").open() as source:
                self.assertEqual(len(list(csv.DictReader(source))), len(profiles) * 15)

    def test_missing_compute_data_still_reports_systems_times(self):
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary)
            profiles = capture_fixture(output / "capture.sqlite")
            (output / "performance/nsys").mkdir(parents=True)
            (output / "performance/nsys/timings.json").write_text(
                json.dumps(dict(cases=profiles))
            )
            errors = write_combined_report(output)
            self.assertIn("Missing Nsight Compute diagnostics", errors)
            report = (output / "nsight/report.md").read_text()
            count = len(list(case_specs()))
            self.assertEqual(
                report.count("| Region | Kernel | GPU total (ms) |"), count
            )
            self.assertEqual(report.count("No solver data"), count - len(profiles))
            self.assertIn("Not sampled", report)


class WorkflowPublication(unittest.TestCase):
    def test_compact_summary_is_published_instead_of_large_detail(self):
        workflow = (
            Path(__file__).resolve().parents[2]
            / ".github/workflows/benchmark_taylor_green_vortex.yml"
        ).read_text()
        start = workflow.index("        publish_nsight_report()")
        end = workflow.index("        trap publish_nsight_report EXIT", start)
        script = textwrap.dedent(workflow[start:end]) + "\npublish_nsight_report\n"
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            directory = root / "results/nsight"
            directory.mkdir(parents=True)
            (directory / "report.md").write_text("x" * (2 * 1024 * 1024))
            (directory / "summary.md").write_text("All cases\n")
            (directory / "summary.ansi").write_text("Colored compact summary\n")
            summary = root / "job-summary.md"
            result = subprocess.run(
                ["bash", "-c", script],
                env=dict(
                    os.environ, CI_ROOT=str(root), GITHUB_STEP_SUMMARY=str(summary)
                ),
                capture_output=True,
                text=True,
                check=True,
            )
            self.assertEqual(summary.read_text(), "All cases\n")
            self.assertEqual(result.stdout, "Colored compact summary\n")

    def test_cancellation_stops_the_compute_container(self):
        workflow = (
            Path(__file__).resolve().parents[2]
            / ".github/workflows/benchmark_taylor_green_vortex.yml"
        ).read_text()
        start = workflow.index("    - name: Collect first kernel invocations")
        start = workflow.index("        set -euo pipefail", start)
        end = workflow.index("    - name:", start)
        script = textwrap.dedent(workflow[start:end])
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            docker = root / "docker"
            docker.write_text(
                "#!/bin/bash\n"
                'if [ "$1" = run ]; then\n'
                '  echo $$ > "${CI_ROOT}/started"\n'
                "  trap '' TERM\n"
                "  while :; do sleep 1; done\n"
                "else\n"
                '  echo "$*" > "${CI_ROOT}/cleanup"\n'
                '  kill -KILL "$(cat "${CI_ROOT}/started")"\n'
                "fi\n"
            )
            docker.chmod(0o755)
            child = subprocess.Popen(
                ["bash", "-c", script],
                env=dict(
                    os.environ,
                    PATH=str(root) + os.pathsep + os.environ["PATH"],
                    CI_ROOT=str(root),
                    BUILD_ROOT=str(root),
                    TARGET_SHA="test",
                    GITHUB_RUN_ID="123",
                    GITHUB_RUN_ATTEMPT="2",
                    FLUID="incompressible",
                    TRANSPORT="ideal",
                    COUPLING="hd",
                ),
                start_new_session=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            )
            try:
                deadline = time.monotonic() + 5
                while not (root / "started").exists():
                    if child.poll() is not None or time.monotonic() > deadline:
                        self.fail("Mock Compute container did not start")
                    time.sleep(0.01)
                os.killpg(child.pid, signal.SIGTERM)
                child.communicate(timeout=5)
                self.assertEqual(child.returncode, 143)
                self.assertEqual(
                    (root / "cleanup").read_text().strip(),
                    "rm -f similie-tgv-123-2-incompressible-ideal-hd-compute",
                )
            finally:
                if child.poll() is None:
                    os.killpg(child.pid, signal.SIGKILL)
                    child.communicate(timeout=5)

    def test_exit_traps_publish_reports_without_hiding_step_failure(self):
        workflow = (
            Path(__file__).resolve().parents[2]
            / ".github/workflows/benchmark_taylor_green_vortex.yml"
        ).read_text()
        for name, phase in (
            ("publish_performance_report", "performance"),
            ("publish_nsight_report", "nsight"),
            ("publish_validation_report", "validation"),
        ):
            start = workflow.index(f"        {name}()")
            end = workflow.index(f"        trap {name} EXIT", start) + len(
                f"        trap {name} EXIT"
            )
            script = "set -euo pipefail\n" + textwrap.dedent(workflow[start:end])
            for status, report_exists, colored in (
                (0, True, False),
                (7, True, False),
                (7, False, False),
                (7, True, True),
            ):
                with (
                    self.subTest(name=name, status=status, report_exists=report_exists),
                    tempfile.TemporaryDirectory() as temporary,
                ):
                    root = Path(temporary)
                    summary = root / "summary.md"
                    report = root / "results" / phase / "report.md"
                    if report_exists:
                        report.parent.mkdir(parents=True)
                        report.write_text("Collected report\n")
                    colored_report = "\x1b[1;31m95\x1b[0m\n"
                    if report_exists and colored and phase == "nsight":
                        report.with_suffix(".ansi").write_text(colored_report)
                    result = subprocess.run(
                        ["bash", "-c", script + f"\nexit {status}\n"],
                        env=dict(
                            os.environ,
                            CI_ROOT=str(root),
                            GITHUB_STEP_SUMMARY=str(summary),
                        ),
                        capture_output=True,
                        text=True,
                    )
                    self.assertEqual(result.returncode, status, result.stderr)
                    if report_exists:
                        self.assertEqual(summary.read_text(), "Collected report\n")
                        self.assertEqual(
                            result.stdout,
                            colored_report
                            if colored and phase == "nsight"
                            else "Collected report\n",
                        )
                    else:
                        self.assertFalse(summary.exists())


if __name__ == "__main__":
    unittest.main()
