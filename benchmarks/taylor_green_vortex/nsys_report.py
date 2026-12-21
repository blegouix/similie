# SPDX-FileCopyrightText: 2026 Baptiste Legouix
# SPDX-License-Identifier: AGPL-3.0-or-later
# AI-GENERATED
"""Capture CUDA/NVTX timelines and summarize TGV operations and their kernels."""

import argparse
from collections import Counter
import html
import json
import math
import os
from pathlib import Path
import sqlite3
import subprocess


# Launch metadata comes from the same CUDA activity as the recorded timing.
LAUNCH_COLUMNS = (
    "registersPerThread",
    "staticSharedMemory",
    "dynamicSharedMemory",
    "gridX",
    "gridY",
    "gridZ",
    "blockX",
    "blockY",
    "blockZ",
)
CUFFT_RANGE = "KokkosFFT::exec_plan[TPL_cufft"


def launch_metrics(activity):
    metrics = {}
    for label, column in (
        ("Registers/thread", "registersPerThread"),
        ("Static shared memory/block (bytes)", "staticSharedMemory"),
        ("Dynamic shared memory/block (bytes)", "dynamicSharedMemory"),
    ):
        if activity[column] is not None:
            metrics[label] = activity[column]
    for label, columns in (
        ("Threads/block", ("blockX", "blockY", "blockZ")),
        ("Blocks/grid", ("gridX", "gridY", "gridZ")),
    ):
        if all(activity[column] is not None for column in columns):
            metrics[label] = math.prod(activity[column] for column in columns)
    return metrics


def profiling_environment():
    connector = Path(
        os.environ.get(
            "SIMILIE_KOKKOS_NVTX_CONNECTOR", "/usr/local/lib/libkp_nvtx_connector.so"
        )
    )
    if not connector.is_file():
        raise FileNotFoundError(f"Missing Kokkos NVTX connector: {connector}")
    environment = os.environ.copy()
    environment["KOKKOS_TOOLS_LIBS"] = str(connector)
    # GPU attribution uses CUDA launch correlation, without adding global fences.
    environment["KOKKOS_TOOLS_GLOBALFENCES"] = "0"
    return environment


def profile_command(command, directory):
    directory.mkdir(parents=True, exist_ok=True)
    environment = profiling_environment()
    # The Kokkos connector emits ordinary NVTX string ranges.
    environment["NSYS_NVTX_PROFILER_REGISTER_ONLY"] = "0"
    return [
        "nsys",
        "profile",
        "--trace=cuda,nvtx",
        "--sample=none",
        "--cpuctxsw=none",
        "--capture-range=nvtx",
        "--nvtx-capture=similie_tgv_iterations",
        "--capture-range-end=stop",
        "--force-overwrite=true",
        f"--output={directory / 'tgv'}",
        *map(str, command),
    ], environment


def iteration_case(name):
    parts = name.split("/")
    if len(parts) >= 4 and parts[0] == "TaylorGreen" and parts[3] == "iteration":
        return "/".join(parts[:3])
    return None


def solver_case(name):
    parts = name.split("/")
    if (
        len(parts) >= 5
        and parts[0] == "TaylorGreen"
        and parts[3:5] == ["iteration", "solver"]
    ):
        return "/".join(parts[:3])
    return None


def covered_duration(intervals):
    end = None
    duration = 0
    for start, stop in sorted(intervals):
        duration += max(0, stop - max(start, end if end is not None else start))
        end = max(stop, end if end is not None else stop)
    return duration


def compatible_fft_names(label, stage, last, names):
    """Prefer the expected conversion kernel when the trace records it."""
    # A real transform converts the representation once. Other stages
    # transform complex coefficients. The first recorded symbol can itself
    # be stale, including an R2C name in the middle of an inverse transform.
    conversion = None
    if label.endswith(("ExecD2Z]", "ExecR2C]")) and stage == 0:
        conversion = "fft_r2c"
    elif label.endswith(("ExecZ2D]", "ExecC2R]")) and stage == last:
        conversion = "fft_c2r"
    if conversion:
        matches = [name for name in names if conversion in name[0]]
        if matches:
            return matches
    return [
        name for name in names if "fft_r2c" not in name[0] and "fft_c2r" not in name[0]
    ]


def resolve_fft_stages(fft_stages):
    last_stage = {}
    for case, device, label, index, _ in fft_stages:
        key = case, device, label
        last_stage[key] = max(last_stage.get(key, 0), index)

    resolved = {}
    names_by_shape = {}
    for stage, counts in fft_stages.items():
        case, device, label, index, shape = stage
        candidates = compatible_fft_names(
            label, index, last_stage[case, device, label], counts
        )
        if candidates:
            names = max(candidates, key=counts.get)
            resolved[stage] = names
            names_by_shape.setdefault((case, device, shape), set()).add(names)

    for stage in fft_stages:
        if stage in resolved:
            continue
        case, device, label, index, shape = stage
        # A stale name can persist for every repetition of one stage. The
        # forward and inverse plans can launch the same complex FFT kernel.
        candidates = compatible_fft_names(
            label,
            index,
            last_stage[case, device, label],
            names_by_shape.get((case, device, shape), ()),
        )
        if len(candidates) == 1:
            resolved[stage] = candidates[0]
    return resolved


def iteration_profiles(database, diagnostics=None, fft_name_resolver=None):
    """Correlate GPU executions with the host NVTX stack at their launch.

    Region totals include nested scopes. Others uses the union of all kernel
    intervals, so overlapping kernels never produce a negative remainder.
    """
    with sqlite3.connect(database) as connection:
        if diagnostics is None:
            diagnostics = {}
        diagnostics.update(
            correlated_activities=0,
            unknown_thread=0,
            outside_iteration=0,
            attributed_kernels=0,
        )
        connection.row_factory = sqlite3.Row
        tables = {
            row[0]
            for row in connection.execute(
                "SELECT name FROM sqlite_master WHERE type='table'"
            )
        }
        ranges = {}
        threads = {}
        cases = {}
        first_iterations = {}
        launches = {}
        fft_stages = {}
        for row in connection.execute("""
            SELECT n.rowid AS id, n.start, n.end, n.globalTid AS tid,
                   coalesce(s.value, n.text, '') AS name
            FROM NVTX_EVENTS n LEFT JOIN StringIds s ON s.id=n.textId
            WHERE n.eventType IN (59,70) AND n.end IS NOT NULL
              AND coalesce(n.domainId,0)=0
            ORDER BY n.globalTid,n.start,n.end DESC
        """):
            scope = dict(row)
            ranges[scope["id"]] = scope
            state = threads.setdefault(scope["tid"], dict(ranges=[], stack=[]))
            stack = state["stack"]
            while stack and stack[-1]["end"] <= scope["start"]:
                stack.pop()
            case = iteration_case(scope["name"])
            if case and scope["name"] == case + "/iteration":
                scope["iteration"] = scope["id"]
                first_iterations.setdefault(case, scope["id"])
            elif stack:
                scope["iteration"] = stack[-1].get("iteration")
            if scope.get("iteration"):
                root = ranges[scope["iteration"]]
                scope["case"] = iteration_case(root["name"])
                profile = cases.setdefault(
                    scope["case"],
                    dict(
                        regions={},
                        sample_ranges=set(),
                        targets=set(),
                        launch_samples={},
                    ),
                )
                if case:
                    scope["devices"] = {}
                    region = profile["regions"].setdefault(
                        scope["name"],
                        dict(
                            name=scope["name"],
                            calls=0,
                            host_ns=0,
                            gpu_ns=0,
                            others_ns=0,
                            others_host_ns=0,
                            kernels={},
                        ),
                    )
                    region["calls"] += 1
                    region["host_ns"] += scope["end"] - scope["start"]
            stack.append(scope)
            state["ranges"].append(scope)
        api_tables = [
            name
            for name in ("CUPTI_ACTIVITY_KIND_RUNTIME", "CUPTI_ACTIVITY_KIND_DRIVER")
            if name in tables
        ]
        api_query = " UNION ALL ".join(
            f"SELECT start,globalTid,correlationId FROM {name}" for name in api_tables
        )
        gpu_queries = []
        for table in (
            "CUPTI_ACTIVITY_KIND_KERNEL",
            "CUPTI_ACTIVITY_KIND_MEMCPY",
            "CUPTI_ACTIVITY_KIND_MEMSET",
        ):
            if table not in tables:
                continue
            is_kernel = table.endswith("KERNEL")
            symbol = "coalesce(m.value,d.value)" if is_kernel else "NULL"
            kernel_name = "NULL"
            columns = set()
            names = (
                "LEFT JOIN StringIds m ON m.id=g.mangledName LEFT JOIN StringIds d ON d.id=g.demangledName"
                if is_kernel
                else ""
            )
            if is_kernel:
                columns = {
                    row["name"]
                    for row in connection.execute(f"PRAGMA table_info({table})")
                }
                if "shortName" in columns:
                    names += " LEFT JOIN StringIds short ON short.id=g.shortName"
                    kernel_name = "coalesce(short.value,d.value,m.value)"
                else:
                    kernel_name = "coalesce(d.value,m.value)"
            metadata = ",".join(
                f"g.{column} AS {column}" if column in columns else f"NULL AS {column}"
                for column in LAUNCH_COLUMNS
            )
            gpu_queries.append(f"""
                SELECT a.start AS launch, a.globalTid AS tid, g.start, g.end,
                       g.deviceId AS device, {symbol} AS symbol, {kernel_name} AS name, {metadata}
                FROM {table} g JOIN apis a ON a.correlationId=g.correlationId
                  AND (a.globalTid & -16777216)=g.globalPid
                  AND a.start<=g.start
                  AND (a.next_start IS NULL OR g.start<a.next_start)
                {names}
            """)
        if not api_query or not gpu_queries:
            raise ValueError("Systems export has no CUDA launch correlation data")
        # Resolve repeated correlation IDs at each GPU activity's timestamp.
        # Selecting the last API in the whole trace can attach an earlier
        # kernel to a future call, outside its original iteration region.
        query = (
            "WITH apis AS (SELECT *,lead(start) OVER (PARTITION BY correlationId,(globalTid & -16777216) ORDER BY start) AS next_start FROM ("
            + api_query
            + ")) "
            + " UNION ALL ".join(gpu_queries)
            + " ORDER BY tid,launch"
        )
        for state in threads.values():
            state.update(position=0, active=[])
        for activity in connection.execute(query):
            diagnostics["correlated_activities"] += 1
            state = threads.get(activity["tid"])
            if state is None:
                diagnostics["unknown_thread"] += 1
                continue
            scopes = state["ranges"]
            active = state["active"]
            while (
                state["position"] < len(scopes)
                and scopes[state["position"]]["start"] <= activity["launch"]
            ):
                scope = scopes[state["position"]]
                while active and active[-1]["end"] <= scope["start"]:
                    active.pop()
                active.append(scope)
                state["position"] += 1
            while active and active[-1]["end"] <= activity["launch"]:
                active.pop()
            if not active or not active[-1].get("case"):
                diagnostics["outside_iteration"] += 1
                continue
            if activity["symbol"] is not None:
                diagnostics["attributed_kernels"] += 1
            profile = cases[active[-1]["case"]]
            # Preserve the innermost operation label, including library scopes.
            # Kernels launched directly in a TGV region use their CUDA name.
            label = "" if iteration_case(active[-1]["name"]) else active[-1]["name"]
            symbol = activity["symbol"]
            if symbol and label.startswith(CUFFT_RANGE):
                # TGV repeats a fixed-size transform in each direction. Systems
                # can reuse stale kernel names after cuFFT destroys a plan.
                # Identify a repeated stage by its position in the transform
                # and its complete launch geometry and resource usage.
                scope = active[-1]
                stage = scope.get("fft_stage", 0)
                scope["fft_stage"] = stage + 1
                shape = tuple(activity[column] for column in LAUNCH_COLUMNS)
                if None not in shape:
                    # Even the first occurrence can be stale. Keep the stage
                    # identity until all repetitions have supplied evidence.
                    symbol = (scope["case"], activity["device"], label, stage, shape)
                    fft_stages.setdefault(symbol, Counter())[
                        activity["symbol"], activity["name"]
                    ] += 1
            first = active[-1]["iteration"] == first_iterations[active[-1]["case"]]
            in_solver = any(
                solver_case(scope["name"]) == active[-1]["case"] for scope in active
            )
            sample_targets = []
            for scope in active:
                if "devices" not in scope:
                    continue
                device = scope["devices"].setdefault(
                    activity["device"],
                    dict(start=activity["start"], end=activity["end"], kernels=[]),
                )
                device["start"] = min(device["start"], activity["start"])
                device["end"] = max(device["end"], activity["end"])
                if activity["symbol"] is None:
                    continue
                device["kernels"].append((activity["start"], activity["end"]))
                region = profile["regions"][scope["name"]]
                key = (label, symbol)
                kernel = region["kernels"].setdefault(
                    key,
                    dict(
                        label=key[0],
                        symbol=key[1],
                        name=activity["name"],
                        calls=0,
                        total_ns=0,
                    ),
                )
                kernel["calls"] += 1
                kernel["total_ns"] += activity["end"] - activity["start"]
                if (
                    first
                    and in_solver
                    and solver_case(scope["name"]) == active[-1]["case"]
                ):
                    target = (scope["name"], *key)
                    if target not in profile["targets"]:
                        profile["sample_ranges"].add(1)
                        profile["targets"].add(target)
                        sample_targets.append(target)
                        profile["launch_samples"][target] = dict(
                            region=scope["name"],
                            label=key[0],
                            symbol=key[1],
                            metrics=launch_metrics(activity),
                            rules=[],
                            replay_passes=None,
                            source="nsys",
                        )
            if activity["symbol"] is not None and first and in_solver:
                launches.setdefault(active[-1]["case"], []).append(
                    (symbol, sample_targets)
                )
        for scope in ranges.values():
            if "devices" not in scope:
                continue
            region = cases[scope["case"]]["regions"][scope["name"]]
            host_intervals = []
            for device in scope["devices"].values():
                duration = device["end"] - device["start"]
                region["gpu_ns"] += duration
                region["others_ns"] += duration - covered_duration(device["kernels"])
                host_intervals.extend(
                    (max(start, scope["start"]), min(end, scope["end"]))
                    for start, end in device["kernels"]
                    if end > scope["start"] and start < scope["end"]
                )
            region["others_host_ns"] += (
                scope["end"] - scope["start"] - covered_duration(host_intervals)
            )
        resolved = resolve_fft_stages(fft_stages)
        if fft_name_resolver is not None:
            for sequence in launches.values():
                fft_launches = [
                    symbol for symbol, _ in sequence if isinstance(symbol, tuple)
                ]
                if set(fft_launches).difference(resolved):
                    first = {}
                    for index, stage in enumerate(fft_launches, 1):
                        first.setdefault(stage, index)
                    # Check all stages of the solver's transforms in the same
                    # capture, including names Systems had inferred.
                    names = fft_name_resolver(fft_launches[: max(first.values())])
                    for stage, name in names.items():
                        # Reuse the spelling in Systems when both profilers
                        # agree on the mangled symbol.
                        resolved[stage] = next(
                            (pair for pair in fft_stages[stage] if pair[0] == name[0]),
                            name,
                        )
        for stage, names in resolved.items():
            counts = fft_stages[stage]
            corrections = sum(counts.values()) - counts.get(names, 0)
            if corrections:
                profile = cases[stage[0]]
                profile["fft_symbol_corrections"] = (
                    profile.get("fft_symbol_corrections", 0) + corrections
                )
        for stage in fft_stages.keys() - resolved.keys():
            case, device, label, index, shape = stage
            name = f"Unresolved cuFFT kernel, stage {index + 1}"
            # Keep the stage's timings and launch attributes, even in a case
            # that uses Systems alone. Give each stage a distinct report key.
            resolved[stage] = (
                f"{name} ({label}, device {device}, launch {shape})",
                name,
            )
            cases[case]["unresolved_fft_stages"] = (
                cases[case].get("unresolved_fft_stages", 0) + 1
            )

        for case, profile in cases.items():
            invocations = {}
            samples = {}
            sample_invocations = []
            # Both profilers count every symbol's calls inside the first
            # iteration, including library launches and repeated operations.
            # Several stages may resolve to the same kernel. Merge their
            # timings and select its first actual launch per region.
            if resolved:
                for region in profile["regions"].values():
                    merged = {}
                    for kernel in region["kernels"].values():
                        if kernel["symbol"] in resolved:
                            kernel["symbol"], kernel["name"] = resolved[
                                kernel["symbol"]
                            ]
                        key = kernel["label"], kernel["symbol"]
                        if key in merged:
                            merged[key]["calls"] += kernel["calls"]
                            merged[key]["total_ns"] += kernel["total_ns"]
                        else:
                            merged[key] = kernel
                    region["kernels"] = merged
            first_samples = {}
            for symbol, targets in launches.get(case, []):
                if symbol in resolved:
                    symbol = resolved[symbol][0]
                invocations[symbol] = invocations.get(symbol, 0) + 1
                selected = []
                for target in targets:
                    key = (target[0], target[1], symbol)
                    if key not in first_samples:
                        first_samples[key] = dict(
                            profile["launch_samples"][target], symbol=symbol
                        )
                        selected.append(key)
                if selected:
                    samples.setdefault(symbol, []).append(invocations[symbol])
                    sample_invocations.extend(
                        [*target, invocations[symbol]] for target in selected
                    )
            profile["targets"] = set(first_samples)
            profile["launch_samples"] = first_samples
            profile["kernel_invocations"] = invocations
            profile["sample_invocations"] = sorted(sample_invocations)
            groups = {}
            # NCU accepts one invocation pattern per run. Group symbols with
            # the same indices to minimize the number of application launches.
            for symbol, indices in samples.items():
                groups.setdefault(tuple(indices), []).append(symbol)
            profile["sample_groups"] = [
                dict(symbols=sorted(symbols), invocations=list(indices))
                for indices, symbols in sorted(groups.items())
            ]
            profile["regions"] = sorted(
                profile["regions"].values(), key=lambda region: region["name"]
            )
            profile["sample_ranges"] = sorted(profile["sample_ranges"])
            profile["targets"] = sorted(profile["targets"])
            profile["launch_samples"] = [
                sample for _, sample in sorted(profile["launch_samples"].items())
            ]
            for region in profile["regions"]:
                region["kernels"] = sorted(
                    region["kernels"].values(),
                    key=lambda kernel: kernel["total_ns"],
                    reverse=True,
                )
        return cases


def markdown(value):
    return (
        html.escape(str(value), quote=False)
        .replace("|", "&#124;")
        .replace("\n", "<br>")
    )


def validate_iteration_setup(cases):
    for case, profile in cases.items():
        for region in profile["regions"]:
            if any(
                name in region["name"]
                for name in (
                    "/preconditioner/build",
                    "/iteration/monitoring",
                    "/iteration/export",
                )
            ):
                raise ValueError(f"Non-iteration work was captured in {region['name']}")
            for kernel in region["kernels"]:
                label = kernel["label"]
                if (
                    label.startswith("similie_cache_")
                    or label == "periodic_poisson_preconditioner"
                ):
                    raise ValueError(
                        f"Setup kernel {label} was captured in {case}: prepare operators before iterations"
                    )


def summarize_profile(directory, expected_cases=None):
    """Export the timeline and use the same launch attribution as the final report.

    NVIDIA's generic NVTX GPU projection reports materialize expensive joins for
    every Kokkos range. They are redundant with iteration_profiles and can exhaust
    the CI runner on full strategy captures.
    """
    report = directory / "tgv.nsys-rep"
    if not report.is_file():
        raise FileNotFoundError(f"Missing nsys capture: {report}")
    database = report.with_suffix(".sqlite")
    print("Exporting Nsight Systems timeline to SQLite", flush=True)
    with (directory / "statistics.log").open("w") as log:
        try:
            subprocess.run(
                [
                    "nsys",
                    "export",
                    "--type=sqlite",
                    "--force-overwrite=true",
                    f"--output={database}",
                    str(report),
                ],
                stdout=log,
                stderr=subprocess.STDOUT,
                check=True,
            )
        except subprocess.CalledProcessError:
            print((directory / "statistics.log").read_text(), flush=True)
            raise
    with sqlite3.connect(database) as connection:
        operations = {
            name: (calls, duration)
            for name, calls, duration in connection.execute("""
                SELECT coalesce(s.value,n.text,''), count(*), sum(n.end-n.start)
                FROM NVTX_EVENTS n LEFT JOIN StringIds s ON s.id=n.textId
                WHERE n.eventType IN (59,70) AND n.end IS NOT NULL
                  AND coalesce(n.domainId,0)=0
                  AND coalesce(s.value,n.text,'') LIKE 'TaylorGreen/N=%'
                GROUP BY coalesce(s.value,n.text,'')
            """)
        }
    if not operations or any(duration <= 0 for _, duration in operations.values()):
        raise ValueError("nsys captured no TGV regions or an empty TGV host region")
    if expected_cases is not None:
        cases = {"/".join(name.split("/")[:3]) for name in operations}
        if cases != set(expected_cases):
            raise ValueError(f"Unexpected profiled cases: {sorted(cases)}")
        for case, iterations in expected_cases.items():
            operation = operations.get(f"{case}/iteration")
            if not operation or operation[0] != iterations:
                raise ValueError(
                    f"Incorrect profiling range count for {case}/iteration"
                )
    print("Attributing CUDA launches to TGV iteration regions", flush=True)
    diagnostics = {}
    data = dict(cases=iteration_profiles(database, diagnostics))
    for case, profile in data["cases"].items():
        if corrections := profile.get("fft_symbol_corrections"):
            print(f"{case} reconciled {corrections} inconsistent cuFFT launch names")
        if unresolved := profile.get("unresolved_fft_stages"):
            print(f"{case} has {unresolved} cuFFT stages with unresolved kernel names")
    validate_iteration_setup(data["cases"])
    if not data["cases"] or any(
        not region["kernels"] or region["gpu_ns"] <= 0
        for case, profile in data["cases"].items()
        for region in profile["regions"]
        if region["name"] == case + "/iteration"
    ):
        empty_cases = [
            case
            for case, profile in data["cases"].items()
            if not any(
                region["name"] == case + "/iteration"
                and region["kernels"]
                and region["gpu_ns"] > 0
                for region in profile["regions"]
            )
        ]
        raise ValueError(
            "nsys captured no kernels within TGV iteration regions; "
            f"empty cases={empty_cases}; attribution={diagnostics}; "
            f"SQLite export retained at {database}"
        )
    (directory / "timings.json").write_text(json.dumps(data, indent=2) + "\n")
    return data


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "directory", type=Path, help="Directory containing tgv.nsys-rep"
    )
    args = parser.parse_args()
    summarize_profile(args.directory.resolve())
