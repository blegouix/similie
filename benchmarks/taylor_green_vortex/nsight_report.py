# SPDX-FileCopyrightText: 2026 Baptiste Legouix
# SPDX-License-Identifier: AGPL-3.0-or-later
# AI-GENERATED
"""Join Systems timings and launch metadata with Compute diagnostics."""

import argparse
import csv
import importlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time

from ci_campaign import execute, suite_cases
from nsys_report import (
    CUFFT_RANGE,
    LAUNCH_COLUMNS,
    iteration_profiles,
    launch_metrics,
    markdown,
    profiling_environment,
    solver_case,
)


METRICS = {
    "SM (%)": "sm__throughput.avg.pct_of_peak_sustained_elapsed",
    "Memory (%)": "gpu__compute_memory_throughput.avg.pct_of_peak_sustained_elapsed",
    "L1/TEX (%)": "l1tex__throughput.avg.pct_of_peak_sustained_elapsed",
    "L2 (%)": "lts__throughput.avg.pct_of_peak_sustained_elapsed",
    "DRAM (%)": "dram__throughput.avg.pct_of_peak_sustained_elapsed",
    "Achieved occupancy (%)": "sm__warps_active.avg.pct_of_peak_sustained_active",
    "Theoretical occupancy (%)": "sm__maximum_warps_per_active_cycle_pct",
    "Active warps/SM": "sm__warps_active.avg.per_cycle_active",
    "Registers/thread": "launch__registers_per_thread",
}

# These direct counters share one hardware pass on the CI GPU. Aggregate SM,
# memory and cache SOL metrics require several passes even when requested alone.
CORE_METRICS = {
    "SM active (%)": "sm__cycles_active.avg.pct_of_peak_sustained_elapsed",
    "L1/TEX bandwidth (%)": "l1tex__t_sectors.avg.pct_of_peak_sustained_elapsed",
    "L2 bandwidth (%)": "lts__t_sectors.avg.pct_of_peak_sustained_elapsed",
    **{
        name: METRICS[name]
        for name in (
            "DRAM (%)",
            "Achieved occupancy (%)",
            "Theoretical occupancy (%)",
            "Active warps/SM",
            "Registers/thread",
        )
    },
}

# These values are launch attributes or occupancy-calculator results, rather
# than hardware counters. No executing-kernel instrumentation is requested.
LAUNCH_METRICS = {
    "Registers/thread": "launch__registers_per_thread",
    "Theoretical occupancy (%)": "sm__maximum_warps_per_active_cycle_pct",
    "Threads/block": "launch__block_size",
    "Blocks/grid": "launch__grid_size",
    "Static shared memory/block (bytes)": "launch__shared_mem_per_block_static",
    "Dynamic shared memory/block (bytes)": "launch__shared_mem_per_block_dynamic",
}


def compute_metrics(detail):
    if detail == "launch":
        return LAUNCH_METRICS
    return {**METRICS, **CORE_METRICS} if detail == "full" else CORE_METRICS


COMPUTE_SOL_GREEN_THRESHOLD = 90


def hottest_kernels(case, plan, count):
    """Rank solver kernels by cumulative CUDA duration.

    Nested NVTX ranges contain the same launches, so adding their times would
    count work repeatedly. Resolve each chosen kernel's first sample to the
    exact symbol/invocation pair recorded in the Systems launch sequence.
    """
    if count == 0:
        return []
    root = next(
        region
        for region in plan["regions"]
        if region["name"] == case + "/iteration/solver"
    )
    indices = {tuple(sample[:3]): sample[3] for sample in plan["sample_invocations"]}
    return [
        dict(
            region=root["name"],
            label=kernel["label"],
            symbol=kernel["symbol"],
            invocation=indices[(root["name"], kernel["label"], kernel["symbol"])],
            total_ns=kernel["total_ns"],
        )
        for kernel in sorted(
            root["kernels"],
            key=lambda kernel: (-kernel["total_ns"], kernel["label"], kernel["symbol"]),
        )[:count]
    ]


def hot_groups(plan, selected, max_launches=32):
    """Keep the detailed capture small even when invocation patterns differ."""
    indices = {}
    for kernel in selected:
        indices.setdefault(kernel["symbol"], set()).add(kernel["invocation"])
    groups = {}
    for symbol, invocations in indices.items():
        groups.setdefault(tuple(sorted(invocations)), []).append(symbol)
    hot_plan = dict(
        kernel_invocations=plan["kernel_invocations"],
        sample_groups=[
            dict(symbols=sorted(symbols), invocations=list(invocations))
            for invocations, symbols in sorted(groups.items())
        ],
    )
    combined = compute_groups(hot_plan, combine=True)
    if combined and combined[0]["launches"] <= max_launches:
        return combined
    return compute_groups(hot_plan, max_launches=max_launches)


def merge_hot_samples(plan, samples, detailed, selected):
    indices = {tuple(sample[:3]): sample[3] for sample in plan["sample_invocations"]}
    launches = {(kernel["symbol"], kernel["invocation"]) for kernel in selected}
    indexed = {(row["region"], row["label"], row["symbol"]): row for row in samples}
    covered = set()
    for row in detailed:
        key = (row["region"], row["label"], row["symbol"])
        # Union filters may capture extra calls. Merge only the exact first
        # samples selected for detailed analysis, including their ancestors.
        if key not in indexed or (row["symbol"], indices.get(key)) not in launches:
            continue
        target = indexed[key]
        if row["metrics"].get("SM (%)") is None:
            raise ValueError(f"Missing Compute SOL for hot kernel {row['symbol']}")
        target["detailed_metrics"] = row["metrics"]
        for name in ("SM (%)", "Memory (%)", "L1/TEX (%)", "L2 (%)"):
            target["metrics"][name] = row["metrics"][name]
        target["rules"].extend(row["rules"])
        target["detailed_replay_passes"] = row["replay_passes"]
        covered.add(key)
    missing = {
        (kernel["region"], kernel["label"], kernel["symbol"]) for kernel in selected
    } - covered
    if missing:
        raise ValueError(f"Missing detailed results for {len(missing)} hot kernels")


def case_specs():
    for spec in suite_cases():
        yield (
            spec.nvtx,
            spec.relative,
            spec.n,
            (
                f"--basis={spec.basis}",
                f"--order={spec.order}",
                f"--{spec.formulation}",
                *spec.flags,
            ),
        )


def nvtx_filter(case):
    name = re.escape(case + "/iteration/solver").replace("/", r"\/")
    return "regex:^" + name + "$/"


def compute_groups(plan, max_launches=32, combine=False):
    if max_launches < 1:
        raise ValueError("Compute batches must contain at least one launch")
    batches = []
    for group in plan["sample_groups"]:
        if "kernel_invocations" in plan:
            for symbol in group["symbols"]:
                if max(group["invocations"]) > plan["kernel_invocations"].get(
                    symbol, 0
                ):
                    raise ValueError(
                        f"Missing first-iteration launch counts for {symbol}"
                    )
        # Keep the exact invocation pattern for each set of symbols. Taking
        # their union also samples unrequested calls and makes NCU retain much
        # larger reports. Bound each process while preserving every target.
        for start in range(0, len(group["invocations"]), max_launches):
            invocations = group["invocations"][start : start + max_launches]
            symbols_per_batch = max_launches // len(invocations)
            for offset in range(0, len(group["symbols"]), symbols_per_batch):
                symbols = group["symbols"][offset : offset + symbols_per_batch]
                batches.append(
                    dict(
                        symbols=symbols,
                        invocations=invocations,
                        launches=len(symbols) * len(invocations),
                    )
                )
    if combine and batches and "kernel_invocations" in plan:
        # One-pass counters need no device-memory backups. Combine their union
        # so that expensive application setup runs only once per core capture.
        symbols = sorted({symbol for group in batches for symbol in group["symbols"]})
        invocations = sorted(
            {index for group in batches for index in group["invocations"]}
        )
        count = sum(
            index <= plan["kernel_invocations"][symbol]
            for symbol in symbols
            for index in invocations
        )
        return [dict(symbols=symbols, invocations=invocations, launches=count)]
    return batches


def compute_command(
    binary,
    directory,
    case,
    n,
    flags,
    fluid,
    transport,
    coupling,
    sample_ranges,
    group,
    detail="core",
    fft_calibration=False,
):
    symbols = "|".join(re.escape(symbol) for symbol in group["symbols"])
    invocations = "|".join(map(str, group["invocations"]))
    count = group.get("launches", len(group["symbols"]) * len(group["invocations"]))
    nvtx = nvtx_filter(case)
    if fft_calibration:
        nvtx += "*/^" + re.escape(CUFFT_RANGE) + r".*\]$"
    return [
        "ncu",
        "--nvtx",
        "--nvtx-include=" + nvtx,
        "--filter-mode=global",
        "--kernel-name-base=mangled",
        "--rename-kernels=off",
        *(
            []
            if fft_calibration
            else [
                "--range-filter=::^(" + "|".join(map(str, sample_ranges)) + ")$",
                f"--kernel-id=::regex:^({symbols})$:^({invocations})$",
            ]
        ),
        f"--launch-count={count}",
        "--kill=yes",
        # Replay each sampled kernel inside one application execution. Replaying
        # the application repeats the expensive solver setup for every counter
        # pass and also requires matching separate solver executions exactly.
        "--replay-mode=kernel",
        # A one-pass sample retains the application's cache history. Detailed
        # replay needs the same cache state for its separate counter passes.
        # Systems supplies timings independently of these diagnostic replays.
        "--cache-control=" + ("all" if detail == "full" else "none"),
        # These reports use hardware counters and launch/occupancy attributes,
        # not instruction or source analysis. Importing the large templated
        # CUDA cubins into every report adds unnecessary processing and I/O.
        "--import-sass=no",
        *(
            []
            if detail == "launch"
            else ["--section=LaunchStats", "--section=Occupancy"]
        ),
        *(["--section=SpeedOfLight"] if detail == "full" else []),
        "--metrics=" + ",".join(compute_metrics(detail).values()),
        "--disable-extra-suffixes",
        "--apply-rules=" + ("no" if detail == "launch" else "yes"),
        "--force-overwrite",
        f"--export={directory / 'kernels'}",
        str(binary),
        f"--{fluid}",
        f"--{transport}",
        f"--{coupling}",
        f"--N={n}",
        *flags,
        "--no-snapshots",
        f"--output-dir={directory}",
        "--benchmark_min_time=1x",
        "--benchmark_repetitions=1",
        "--benchmark_min_warmup_time=0",
        f"--benchmark_out={directory / 'benchmark.json'}",
        "--benchmark_out_format=json",
    ]


def report_api(directory):
    executable = shutil.which("ncu")
    if executable is None:
        raise FileNotFoundError("Nsight Compute (ncu) is missing from the CUDA image")
    version = subprocess.check_output([executable, "--version"], text=True)
    (directory / "version.txt").write_text(version)
    release = re.search(r"Version (\d+\.\d+\.\d+)", version)
    roots = [
        Path(executable).resolve().parent,
        Path(executable).resolve().parent.parent,
    ]
    if release:
        roots += sorted(Path("/opt/nvidia/nsight-compute").glob(release[1] + "*"))
    candidates = [root / "extras/python" for root in roots]
    if os.environ.get("SIMILIE_NCU_PYTHON_PATH"):
        candidates.insert(0, Path(os.environ["SIMILIE_NCU_PYTHON_PATH"]))
    for path in candidates:
        if (path / "ncu_report.py").is_file():
            sys.path.insert(0, str(path))
            return importlib.import_module("ncu_report")
    raise FileNotFoundError(
        "Cannot locate the matching Nsight Compute extras/python API"
    )


def read_compute_report(
    path, api, expected_launches=None, detail="full", preserve_launches=False
):
    report = api.load_report(str(path))
    kernels = [] if preserve_launches else {}
    launches = 0
    for index in range(report.num_ranges()):
        section = report.range_by_idx(index)
        for action_index in range(section.num_actions()):
            action = section.action_by_idx(action_index)
            symbol = action.name(api.IAction.NameBase_MANGLED)
            state = action.nvtx_state()
            stack = []
            if state is not None:
                for domain_id in state.domains():
                    domain = state.domain_by_id(domain_id)
                    if domain.name() in ("", "<default domain>"):
                        stack = list(domain.push_pop_ranges())
            regions = [name for name in stack if solver_case(name)]
            if not regions:
                continue
            label = "" if solver_case(stack[-1]) else stack[-1]
            launches += 1
            passes = action.metric_by_name("profiler__replayer_passes")
            passes = passes.as_double() if passes and passes.has_value() else None
            if detail == "core" and passes != 1:
                raise ValueError(
                    f"Core profiling requires one pass; captured {passes}: {path}"
                )
            if detail == "launch" and passes is not None and passes > 1:
                raise ValueError(
                    f"Launch metadata unexpectedly required replay: {path}"
                )
            metrics = {}
            for metric_label, name in compute_metrics(detail).items():
                metric = action.metric_by_name(name)
                value = metric.as_double() if metric and metric.has_value() else None
                metrics[metric_label] = (
                    value if value is not None and math.isfinite(value) else None
                )
                if detail in ("core", "launch") and metrics[metric_label] is None:
                    raise ValueError(f"Missing {detail} metric {name}: {path}")
            rules = []
            for rule in action.rule_results():
                if rule.has_rule_message():
                    message = rule.rule_message()
                    rules.append(
                        dict(
                            name=rule.name(),
                            section=rule.section_identifier(),
                            title=message["title"],
                            message=message["message"],
                            type=message.get("type"),
                            focus_metrics=rule.focus_metrics()
                            if hasattr(rule, "focus_metrics")
                            else [],
                        )
                    )
            for region in regions:
                sample = dict(
                    region=region,
                    label=label,
                    symbol=symbol,
                    metrics=metrics,
                    rules=rules,
                    replay_passes=passes,
                )
                if preserve_launches:
                    sample["action_index"] = launches
                    if detail == "launch" and label.startswith(CUFFT_RANGE):
                        sample["name"] = action.name(api.IAction.NameBase_FUNCTION)
                    kernels.append(sample)
                else:
                    # Shared ancestors retain their first sample; sibling
                    # regions retain distinct samples for the same symbol.
                    kernels.setdefault((region, label, symbol), sample)
    if expected_launches is not None and launches != expected_launches:
        raise ValueError(
            f"Compute captured {launches} launches; expected {expected_launches} first invocations: {path}"
        )
    if not kernels:
        raise ValueError(
            f"Compute captured no kernels inside the iteration NVTX region: {path}"
        )
    return kernels if preserve_launches else list(kernels.values())


def read_compute_report_isolated(path, directory, expected_launches, detail="full"):
    # The native report reader can retain allocations after its Python objects
    # are gone. Exit after each report so they cannot accumulate in the campaign
    # process while the next GPU application is running.
    return json.loads(
        subprocess.check_output(
            [
                sys.executable,
                str(Path(__file__).resolve()),
                "read-compute",
                "--output",
                str(directory),
                "--compute-report",
                str(path),
                "--expected-launches",
                str(expected_launches),
                "--detail",
                detail,
                "--preserve-launches",
            ],
            text=True,
            timeout=120,
        )
    )


def reconcile_compute_invocations(plan, group, samples):
    """Use selected launch indices to recover Systems NVTX labels exactly."""
    labels = {
        (region, symbol, invocation): label
        for region, label, symbol, invocation in plan["sample_invocations"]
    }
    selected = {
        symbol: [
            invocation
            for invocation in group["invocations"]
            if invocation <= plan["kernel_invocations"].get(symbol, 0)
        ]
        for symbol in group["symbols"]
    }
    action_numbers = {}
    previous_action = {}
    for sample in samples:
        symbol = sample["symbol"]
        action_index = sample["action_index"]
        if previous_action.get(symbol) != action_index:
            action_numbers[symbol] = action_numbers.get(symbol, 0) + 1
            previous_action[symbol] = action_index
        number = action_numbers[symbol]
        if number > len(selected.get(symbol, [])):
            continue
        invocation = selected[symbol][number - 1]
        expected_label = labels.get((sample["region"], symbol, invocation))
        if expected_label is not None:
            # Keep Compute's independent transform direction. A mismatch
            # must remain visible to the coverage check.
            if expected_label.startswith(CUFFT_RANGE) or sample["label"].startswith(
                CUFFT_RANGE
            ):
                continue
            sample["label"] = expected_label


def capture_batch(command, directory, environment, timeout, expected, detail):
    execute(command, directory, environment, timeout=timeout, stream_output=False)
    reports = [
        path
        for path in directory.glob("kernels.ncu-rep*")
        if path.suffix in (".ncu-rep", ".ncu-repz")
    ]
    if len(reports) != 1:
        raise FileNotFoundError(f"Expected one Compute report in {directory}")
    return read_compute_report_isolated(reports[0], directory.parent, expected, detail)


def match_fft_launches(case, stages, captured):
    launches = [row for row in captured if row["region"] == case + "/iteration/solver"]
    if len(launches) != len(stages):
        raise ValueError(
            f"Compute captured the wrong number of cuFFT launches for {case}"
        )
    names = {}
    for stage, sample in zip(stages, launches):
        _, _, label, _, shape = stage
        metrics = launch_metrics(dict(zip(LAUNCH_COLUMNS, shape)))
        if sample["label"] != label or any(
            sample["metrics"].get(key) != value for key, value in metrics.items()
        ):
            raise ValueError(
                f"Compute cuFFT launch does not match Systems for {case}: {stage}"
            )
        name = (sample["symbol"], sample["name"])
        if names.setdefault(stage, name) != name:
            raise ValueError(
                f"Compute found different cuFFT symbols for {case}: {stage}"
            )
    return names


def capture_fft_names(
    stages,
    binary,
    directory,
    case,
    n,
    flags,
    fluid,
    transport,
    coupling,
    environment,
    timeout,
):
    print(f"  Resolving cuFFT names from {len(stages)} Compute launches", flush=True)
    captured = capture_batch(
        compute_command(
            binary,
            directory,
            case,
            n,
            flags,
            fluid,
            transport,
            coupling,
            [],
            dict(symbols=[], invocations=[], launches=len(stages)),
            "launch",
            fft_calibration=True,
        ),
        directory,
        environment,
        timeout,
        len(stages),
        "launch",
    )
    return match_fft_launches(case, stages, captured)


def capture_groups(
    binary,
    directory,
    case,
    n,
    flags,
    fluid,
    transport,
    coupling,
    plan,
    groups,
    detail,
    environment,
    timeout,
    samples=None,
):
    if samples is None:
        samples = []
    for index, group in enumerate(groups, 1):
        batch_directory = directory / f"batch-{index}"
        expected = group["launches"]
        print(
            f"  {detail} profiler process {index}/{len(groups)}: "
            f"capture {expected} launches, then stop",
            flush=True,
        )
        started = time.monotonic()
        captured = capture_batch(
            compute_command(
                binary,
                batch_directory,
                case,
                n,
                flags,
                fluid,
                transport,
                coupling,
                plan["sample_ranges"],
                group,
                detail,
            ),
            batch_directory,
            environment,
            timeout,
            expected,
            detail,
        )
        print(
            f"  Capture and report read finished in {time.monotonic() - started:.1f} s",
            flush=True,
        )
        reconcile_compute_invocations(plan, group, captured)
        deduplicated = {}
        for sample in captured:
            sample.pop("action_index")
            key = (sample["region"], sample["label"], sample["symbol"])
            deduplicated.setdefault(key, sample)
        samples.extend(deduplicated.values())
    return samples


def systems_launch_samples(plan, output, relative, case):
    if "launch_samples" not in plan:
        # Older saved timing JSON can be upgraded from its existing trace.
        for database in (
            output / "performance/nsys" / relative / "tgv.sqlite",
            output / "performance/nsys/tgv.sqlite",
        ):
            if database.is_file():
                upgraded = iteration_profiles(database)
                if case in upgraded:
                    plan = upgraded[case]
                    break
    if "launch_samples" not in plan:
        raise ValueError(
            f"Missing Systems launch metadata for {case}; regenerate the Systems capture"
        )
    samples = plan["launch_samples"]
    if any(not sample["metrics"] for sample in samples):
        raise ValueError(f"Systems export lacks CUDA launch attributes for {case}")
    return samples


def profile_cases(
    binary,
    output,
    fluid,
    transport,
    coupling,
    batch_timeout=3600,
    detail="full",
    hot_kernels=20,
):
    directory = output / "ncu"
    directory.mkdir(parents=True, exist_ok=True)
    results = dict(
        configuration=f"{fluid}_{transport}_{coupling}",
        detail=detail,
        hot_kernels={},
        hot_kernel_skips={},
        cases={},
        errors=[],
    )
    try:
        environment = profiling_environment()
        timings_path = output / "performance/nsys/timings.json"
        timings = json.loads(timings_path.read_text())
        systems = timings["cases"]
        database = timings_path.with_name("tgv.sqlite")
        needs_hot = detail == "hybrid" and hot_kernels > 0
        needs_metadata = any(
            "kernel_invocations" not in plan
            or (needs_hot and "sample_invocations" not in plan)
            for plan in systems.values()
        )
        if database.is_file() and needs_metadata:
            # Older captures can supply the counts without rerunning the
            # performance suite or changing its saved timing report.
            systems = iteration_profiles(database)
        elif needs_hot and needs_metadata:
            raise ValueError(
                "Hybrid profiling needs sample_invocations or the original tgv.sqlite export"
            )
        for case, relative, n, flags in case_specs():
            case_directory = directory / relative
            case_directory.mkdir(parents=True, exist_ok=True)
            try:
                plan = systems[case]
                if not plan["sample_ranges"]:
                    results["cases"][case] = []
                    continue
                if n >= 128:
                    results["hot_kernel_skips"][case] = (
                        "N=128 and above use Systems launch metadata only; no Compute execution"
                    )
                    print(
                        f"\nSystems launch metadata: {case}; no additional application execution",
                        flush=True,
                    )
                    results["cases"][case] = systems_launch_samples(
                        plan, output, relative, case
                    )
                else:
                    if plan.get("unresolved_fft_stages"):
                        case_database = timings_path.parent / relative / "tgv.sqlite"
                        if not case_database.is_file():
                            case_database = database

                        def resolve_fft_names(stages):
                            if stages[0][0] != case:
                                return {}
                            return capture_fft_names(
                                stages,
                                binary,
                                case_directory / "fft-calibration",
                                case,
                                n,
                                flags,
                                fluid,
                                transport,
                                coupling,
                                environment,
                                batch_timeout,
                            )

                        if not case_database.is_file():
                            raise FileNotFoundError(
                                f"Missing Systems trace for cuFFT recovery: {case}"
                            )
                        plan = iteration_profiles(
                            case_database, fft_name_resolver=resolve_fft_names
                        )[case]
                        systems[case] = plan
                        timings["cases"][case] = plan
                        temporary = timings_path.with_suffix(".tmp")
                        temporary.write_text(json.dumps(timings, indent=2) + "\n")
                        temporary.replace(timings_path)
                    capture_detail = (
                        "full"
                        if detail == "full"
                        else "launch"
                        if detail == "launch"
                        else "core"
                    )
                    groups = compute_groups(
                        plan, combine=capture_detail in ("core", "launch")
                    )
                    count = sum(group["launches"] for group in groups)
                    print(
                        f"\nNsight Compute: {case}: {count} kernel calls covering all first samples; "
                        f"{len(groups)} application executions (kernel replay for counter passes)",
                        flush=True,
                    )
                    results["cases"][case] = []
                    results["cases"][case] = capture_groups(
                        binary,
                        case_directory,
                        case,
                        n,
                        flags,
                        fluid,
                        transport,
                        coupling,
                        plan,
                        groups,
                        capture_detail,
                        environment,
                        batch_timeout,
                        samples=results["cases"][case],
                    )
                (directory / "results.json").write_text(
                    json.dumps(results, indent=2) + "\n"
                )
                sampled = {
                    (row["region"], row["label"], row["symbol"])
                    for row in results["cases"][case]
                }
                missing = set(map(tuple, plan["targets"])) - sampled
                if missing:
                    raise ValueError(
                        f"Missing Compute samples for {len(missing)} first-iteration region/kernel pairs"
                    )
                if needs_hot and n < 128:
                    selected = hottest_kernels(case, plan, hot_kernels)
                    results["hot_kernels"][case] = selected
                    focused_groups = hot_groups(plan, selected)
                    print(
                        f"  Detailed analysis: {len(selected)} hottest kernels by cumulative GPU time; "
                        f"{len(focused_groups)} application executions",
                        flush=True,
                    )
                    detailed = capture_groups(
                        binary,
                        case_directory / "hot",
                        case,
                        n,
                        flags,
                        fluid,
                        transport,
                        coupling,
                        plan,
                        focused_groups,
                        "full",
                        environment,
                        batch_timeout,
                    )
                    merge_hot_samples(plan, results["cases"][case], detailed, selected)
            except Exception as error:
                results["errors"].append(f"{case}: {error}")
                print(results["errors"][-1], flush=True)
                # A broken capture cannot provide a complete report. Preserve
                # collected results and stop before repeating an expensive
                # failure for every remaining case.
                raise
            finally:
                (directory / "results.json").write_text(
                    json.dumps(results, indent=2) + "\n"
                )
    except Exception as error:
        if not results["errors"]:
            results["errors"].append(str(error))
        raise
    finally:
        (directory / "results.json").write_text(json.dumps(results, indent=2) + "\n")


def diagnostic_text(sample):
    if sample is None:
        return "Not sampled"
    diagnostics = []
    seen = set()
    for rule in sample["rules"]:
        title = rule["title"] or rule["name"]
        detail = re.sub(
            r"@url:([^:]+):(https?://[^@]+)@", r"[\1](\2)", rule["message"].strip()
        )
        diagnostic = f"{title}: {detail}" if detail else title
        if diagnostic not in seen:
            diagnostics.append(diagnostic)
            seen.add(diagnostic)
    for name in (
        "SM (%)",
        "L1/TEX bandwidth (%)",
        "L2 bandwidth (%)",
        "L1/TEX (%)",
        "L2 (%)",
        "DRAM (%)",
    ):
        value = sample["metrics"].get(name)
        if value is not None and value >= 85:
            label = "Compute SOL" if name == "SM (%)" else name.removesuffix(" (%)")
            diagnostics.append(f"Near sustained capacity: {label} {value:.1f}%.")
    return "\n".join(diagnostics) or "No stored rule warnings."


def format_number(value, scale=1):
    return "—" if value is None else f"{value / scale:.6g}"


def kernel_display_label(kernel):
    label = kernel["label"]
    if label.startswith("similie_"):
        return label
    name = kernel.get("name") or kernel["symbol"]
    return f"{name} ({label})" if label else name


def limiting_metrics(metrics, rules=()):
    """Flag saturation and native high-priority focus metrics."""
    values = {
        name: metrics[name]
        for name in (
            "SM (%)",
            "L1/TEX (%)",
            "L2 (%)",
            "DRAM (%)",
            "L1/TEX bandwidth (%)",
            "L2 bandwidth (%)",
        )
        if metrics.get(name) is not None
    }
    highlights = {name: 31 for name, value in values.items() if value >= 85}
    metric_names = {
        metric: name for name, metric in {**METRICS, **CORE_METRICS}.items()
    }
    metric_names["smsp__maximum_warps_avg_per_active_cycle"] = (
        "Theoretical occupancy (%)"
    )
    for rule in rules:
        for focus in rule.get("focus_metrics", []):
            name = metric_names.get(focus["name"])
            if name is not None and focus["severity"] == 2:
                highlights[name] = 31
    return highlights


def combined_rows(case, profile, samples):
    indexed = {(row["region"], row["label"], row["symbol"]): row for row in samples}
    for region in sorted(
        profile.get("regions", []),
        key=lambda region: (-region["gpu_ns"], region["name"]),
    ):
        common = dict(case=case, region=region["name"])
        yield dict(
            **common,
            kind="region",
            label="Total",
            symbol="",
            calls=region["calls"],
            nvtx_ns=region["host_ns"],
            total_ns=region["gpu_ns"],
            mean_ns=None,
            metrics={},
            rules=[],
            analysis="—",
        )
        counts = {}
        indices = {}
        kernels = sorted(
            region["kernels"], key=lambda kernel: kernel["total_ns"], reverse=True
        )
        for kernel in kernels:
            label = kernel_display_label(kernel)
            counts[label] = counts.get(label, 0) + 1
        for kernel in kernels:
            sample = indexed.get((region["name"], kernel["label"], kernel["symbol"]))
            label = kernel_display_label(kernel)
            indices[label] = indices.get(label, 0) + 1
            display_label = label
            if counts[label] > 1:
                display_label += f" [{indices[label]}]"
            yield dict(
                **common,
                kind="kernel",
                label=kernel["label"],
                display_label=display_label,
                symbol=kernel["symbol"],
                calls=kernel["calls"],
                nvtx_ns=None,
                total_ns=kernel["total_ns"],
                mean_ns=kernel["total_ns"] / kernel["calls"],
                metrics=sample["metrics"] if sample else {},
                rules=sample["rules"] if sample else [],
                analysis=diagnostic_text(sample),
                detailed_replay_passes=sample.get("detailed_replay_passes")
                if sample
                else None,
            )
        yield dict(
            **common,
            kind="others",
            label="Others",
            symbol="",
            calls=None,
            nvtx_ns=region["others_host_ns"],
            total_ns=region["others_ns"],
            mean_ns=None,
            metrics={},
            rules=[],
            analysis="—",
        )


def report_metrics(compute):
    metrics = next(
        (
            sample["metrics"]
            for samples in compute.get("cases", {}).values()
            for sample in samples
        ),
        {},
    )
    visible = {}
    if compute.get("detail", "full") in ("hybrid", "full"):
        visible["Compute SOL (%)"] = "SM (%)"
    if (
        compute.get("detail", "full") != "full"
        or metrics.get("SM active (%)") is not None
    ):
        visible["SM active (%)"] = "SM active (%)"
    if metrics.get("L1/TEX bandwidth (%)") is not None:
        visible.update(
            {"L1/TEX BW (%)": "L1/TEX bandwidth (%)", "L2 BW (%)": "L2 bandwidth (%)"}
        )
    elif compute.get("detail", "full") == "full":
        visible.update({"L1/TEX SOL (%)": "L1/TEX (%)", "L2 SOL (%)": "L2 (%)"})
    else:
        # Earlier core captures did not retain their normalization denominators.
        # Keep their original units rather than inventing a peak bandwidth.
        visible.update(
            {
                "L1/TEX (Gsector/s)": "L1/TEX (sector/s)",
                "L2 (Gsector/s)": "L2 (sector/s)",
            }
        )
    visible.update(
        {
            "DRAM SOL (%)": "DRAM (%)",
            "Occupancy (%)": "Achieved occupancy (%)",
            "Theoretical occupancy (%)": "Theoretical occupancy (%)",
            "Warps/SM": "Active warps/SM",
            "Registers/thread": "Registers/thread",
        }
    )
    for name in LAUNCH_METRICS:
        if name not in visible.values() and any(
            sample["metrics"].get(name) is not None
            for samples in compute.get("cases", {}).values()
            for sample in samples
        ):
            visible[name] = name
    return visible


def metric_cells(row, visible_metrics):
    cells = [
        format_number(
            row["metrics"].get(name), 1e9 if name.endswith("(sector/s)") else 1
        )
        for name in visible_metrics.values()
    ]
    ansi = cells.copy()
    highlights = limiting_metrics(row["metrics"], row["rules"])
    for index, (label, name) in enumerate(visible_metrics.items()):
        value = row["metrics"].get(name)
        color = highlights.get(name)
        if (
            label == "Compute SOL (%)"
            and value is not None
            and value >= COMPUTE_SOL_GREEN_THRESHOLD
        ):
            color = 32
        if color is not None and value is not None:
            ansi[index] = f"\x1b[1;{color}m{cells[index]}\x1b[0m"
            cells[index] = f"**{cells[index]}**"
    return cells, ansi


def compact_report(systems, compute, visible_metrics):
    """Show every case within GitHub's one-MiB per-step summary limit."""
    lines = ["# TGV profiling summary"]
    ansi_lines = {}
    for case, _, _, _ in case_specs():
        rows = list(
            combined_rows(
                case,
                systems.get("cases", {}).get(case, {}),
                compute.get("cases", {}).get(case, []),
            )
        )
        lines += [
            "",
            "",
            "## " + markdown(case.removeprefix("TaylorGreen/")),
            "",
            "| NVTX range | GPU total (ms) | Host total (ms) | Calls |",
            "| --- | --- | --- | --- |",
        ]
        for row in rows:
            if row["kind"] == "region":
                name = row["region"].removeprefix(case + "/")
                lines.append(
                    "| "
                    + " | ".join(
                        [
                            markdown(name),
                            format_number(row["total_ns"], 1e6),
                            format_number(row["nvtx_ns"], 1e6),
                            format_number(row["calls"]),
                        ]
                    )
                    + " |"
                )
        lines += [
            "",
            "| Kernel | GPU total (ms) | Calls | "
            + " | ".join(visible_metrics)
            + " | Analysis |",
            "| " + " | ".join("---" for _ in range(4 + len(visible_metrics))) + " |",
        ]
        kernels = sorted(
            (
                row
                for row in rows
                if row["kind"] == "kernel"
                and row["region"] == case + "/iteration/solver"
            ),
            key=lambda row: (-row["total_ns"], row["label"], row["symbol"]),
        )[: max(10, len(compute.get("hot_kernels", {}).get(case, [])))]
        if not rows:
            lines.append(
                "| "
                + " | ".join(["No solver data"] + ["—"] * (3 + len(visible_metrics)))
                + " |"
            )
        for row in kernels:
            label = row.get("display_label", row["label"])
            if len(label) > 140:
                label = label[:137] + "…"
            analysis = row["analysis"].replace("\n", " ")
            if len(analysis) > 200:
                analysis = analysis[:197] + "…"
            cells, ansi = metric_cells(row, visible_metrics)
            start = [
                markdown(label),
                format_number(row["total_ns"], 1e6),
                format_number(row["calls"]),
            ]
            end = [markdown(analysis)]
            ansi_lines[len(lines)] = "| " + " | ".join(start + ansi + end) + " |"
            lines.append("| " + " | ".join(start + cells + end) + " |")
    if compute.get("errors"):
        lines += ["", "Collection errors: " + markdown("; ".join(compute["errors"]))]
    text = "\n".join(lines) + "\n"
    if len(text.encode()) > 1024 * 1024:
        raise ValueError("Profiling summary exceeds GitHub's one-MiB step limit")
    return text, "\n".join(
        ansi_lines.get(index, line) for index, line in enumerate(lines)
    ) + "\n"


def write_combined_report(output):
    systems_path = output / "performance/nsys/timings.json"
    compute_path = output / "ncu/results.json"
    systems = json.loads(systems_path.read_text()) if systems_path.is_file() else {}
    compute = json.loads(compute_path.read_text()) if compute_path.is_file() else {}
    detail = compute.get("detail", "full")
    errors = list(compute.get("errors", []))
    if not systems:
        errors.append("Missing Nsight Systems timings")
    if not compute:
        errors.append("Missing Nsight Compute diagnostics")
    lines = [
        "# TGV iteration profiles",
        "",
        "Systems supplies all timings/counts and N128 launch metadata; Compute supplies N64 diagnostics. "
        "NVTX durations are host times; GPU totals span each region's first to last GPU activity. "
        "Regions include nested scopes and all CUDA kernels, including library kernels. "
        "Others is time outside all reported kernels, including transfers and gaps; overlaps count once. "
        "Cache BW is sector throughput relative to sustained sector-service capacity. "
        "Full symbols and metric values are in the artifacts. "
        "N128 uses Systems launch metadata only; hardware counters and theoretical occupancy are not measured.",
    ]
    if detail != "full":
        lines += [
            "",
            "Base diagnostics use one counter pass per selected launch, including native launch/occupancy analysis. "
            "SM active is the fraction of active SM cycles, not SM peak throughput. "
            "L1/TEX and L2 BW are sector throughput relative to their respective sustained capacities, "
            "not cache hit rates or aggregate cache SOL. DRAM SOL is relative to sustained peak DRAM throughput. "
            "In hybrid mode the hottest solver kernels, ranked by cumulative GPU time in the solver range, "
            "also receive multipass Compute SOL and detailed Nsight analysis. "
            "Caches are reset between detailed replay passes for consistent counters. "
            "A dash means that metric was not measured for that sample.",
        ]
    else:
        lines += [
            "",
            "Full diagnostics collect aggregate SM, memory and cache SOL with multiple counter passes. "
            "L1/TEX, L2 and DRAM SOL are percentages of sustained peak throughput, not cache hit rates. "
            "Nsight Compute rule analysis is shown per kernel.",
        ]
    for case, reason in compute.get("hot_kernel_skips", {}).items():
        lines += [
            "",
            "Detailed profiling skipped for "
            + markdown(case)
            + ": "
            + markdown(reason),
        ]
    lines += [
        "",
        "NVTX ranges are sorted by decreasing GPU duration; kernels within each range by decreasing cumulative GPU time. "
        "Red/bold marks throughput at least 85% of sustained capacity or a high-priority Nsight focus metric. "
        f"Green/bold Compute SOL marks at least {COMPUTE_SOL_GREEN_THRESHOLD}% of peak. "
        "High SM activity or low occupancy alone is not treated as proof of a bottleneck.",
    ]
    if compute.get("configuration"):
        lines += ["", markdown(compute["configuration"])]
    if errors:
        lines += ["", "Collection errors: " + markdown("; ".join(errors))]
    visible_metrics = report_metrics(compute)
    if "L1/TEX (Gsector/s)" in visible_metrics:
        lines += [
            "",
            "This older capture stored cache traffic rates without peak denominators. "
            "Its original Gsector/s units are preserved; a new capture is required for bandwidth percentages.",
        ]
    columns = [
        "Region",
        "Kernel",
        "GPU total (ms)",
        "Calls",
        "Mean kernel (µs)",
        *visible_metrics,
        "Analysis",
    ]
    records = []
    ansi_rows = {}
    for case, _, _, _ in case_specs():
        profile = systems.get("cases", {}).get(case, {})
        samples = compute.get("cases", {}).get(case, [])
        lines += [
            "",
            "",
            "## " + markdown(case.removeprefix("TaylorGreen/")),
            "",
        ]
        if profile.get("unresolved_fft_stages"):
            lines += [
                "Nsight Systems could not identify some cuFFT kernels. "
                "Their timings and launch attributes are listed by transform stage.",
                "",
            ]
        lines += [
            "| " + " | ".join(columns) + " |",
            "| " + " | ".join("---" for _ in columns) + " |",
        ]
        rows = list(combined_rows(case, profile, samples))
        if not rows:
            lines.append(
                "| "
                + " | ".join(["No solver data"] + ["—"] * (len(columns) - 1))
                + " |"
            )
        last_region = None
        for row in rows:
            if row["kind"] == "region" and last_region is not None:
                # An empty row gives each NVTX section visual breathing room
                # while keeping one table per benchmark case.
                lines.append("| " + " | ".join("" for _ in columns) + " |")
            region = (
                row["region"].removeprefix(case + "/")
                if row["kind"] == "region"
                else ""
            )
            cells = [
                region,
                row.get("display_label", row["label"]),
                format_number(row["total_ns"], 1e6),
                format_number(row["calls"]),
                format_number(row["mean_ns"], 1e3),
            ]
            cells = [markdown(cell) for cell in cells]
            values, colored = metric_cells(row, visible_metrics)
            ansi_cells = cells + colored + [markdown(row["analysis"])]
            cells += values + [markdown(row["analysis"])]
            ansi_rows[len(lines)] = "| " + " | ".join(ansi_cells) + " |"
            lines.append("| " + " | ".join(cells) + " |")
            if row["kind"] == "region":
                last_region = row["region"]
        records.extend(rows)
    directory = output / "nsight"
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "report.md").write_text("\n".join(lines) + "\n")
    (directory / "report.ansi").write_text(
        "\n".join(ansi_rows.get(index, line) for index, line in enumerate(lines)) + "\n"
    )
    (directory / "report.json").write_text(
        json.dumps(
            dict(
                detail=detail,
                rows=records,
                hot_kernels=compute.get("hot_kernels", {}),
                hot_kernel_skips=compute.get("hot_kernel_skips", {}),
                errors=errors,
            ),
            indent=2,
        )
        + "\n"
    )
    summary, ansi_summary = compact_report(
        systems, dict(compute, errors=errors), visible_metrics
    )
    (directory / "summary.md").write_text(summary)
    (directory / "summary.ansi").write_text(ansi_summary)
    with (directory / "report.csv").open("w", newline="") as destination:
        writer = csv.DictWriter(
            destination,
            fieldnames=[
                "case",
                "region",
                "kind",
                "label",
                "symbol",
                "calls",
                "nvtx_ns",
                "total_ns",
                "mean_ns",
                *METRICS,
                *(name for name in CORE_METRICS if name not in METRICS),
                *(
                    name
                    for name in LAUNCH_METRICS
                    if name not in METRICS and name not in CORE_METRICS
                ),
                "L1/TEX (sector/s)",
                "L2 (sector/s)",
                "analysis",
                "rules",
            ],
            extrasaction="ignore",
        )
        writer.writeheader()
        writer.writerows(
            dict(row, **row["metrics"], rules=json.dumps(row["rules"]))
            for row in records
        )
    return errors


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("compute", "report", "read-compute"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--binary", type=Path)
    parser.add_argument("--fluid", choices=("incompressible", "compressible"))
    parser.add_argument("--transport", choices=("ideal", "resistive"))
    parser.add_argument("--coupling", choices=("hd", "ehd", "mhd", "fmhd"))
    parser.add_argument("--compute-report", type=Path)
    parser.add_argument("--expected-launches", type=int)
    parser.add_argument("--preserve-launches", action="store_true")
    parser.add_argument(
        "--detail",
        choices=("hybrid", "core", "full", "launch"),
        default="full",
        help="Hybrid analyzes hot kernels; core is one pass; full analyzes all kernels; launch collects metadata. N128 always uses launch metadata",
    )
    parser.add_argument(
        "--hot-kernels",
        type=int,
        default=20,
        help="Hot kernels per case in hybrid mode",
    )
    parser.add_argument(
        "--batch-timeout", type=int, default=3600, help="Maximum seconds per NCU batch"
    )
    args = parser.parse_args()
    if args.phase == "read-compute":
        if args.detail == "hybrid":
            parser.error(
                "read-compute requires --detail=core, --detail=full or --detail=launch"
            )
        if args.compute_report is None or args.expected_launches is None:
            parser.error(
                "read-compute requires --compute-report and --expected-launches"
            )
        print(
            json.dumps(
                read_compute_report(
                    args.compute_report,
                    report_api(args.output),
                    args.expected_launches,
                    args.detail,
                    args.preserve_launches,
                )
            )
        )
    elif args.phase == "compute":
        if args.hot_kernels < 0:
            parser.error("compute requires a nonnegative --hot-kernels")
        if args.batch_timeout < 1:
            parser.error("compute requires a positive --batch-timeout")
        if not all((args.binary, args.fluid, args.transport, args.coupling)):
            parser.error(
                "compute requires --binary, --fluid, --transport and --coupling"
            )
        profile_cases(
            args.binary.resolve(),
            args.output.resolve(),
            args.fluid,
            args.transport,
            args.coupling,
            args.batch_timeout,
            args.detail,
            args.hot_kernels,
        )
    elif write_combined_report(args.output.resolve()):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
