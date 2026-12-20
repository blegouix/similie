#!/usr/bin/env bash

# SPDX-FileCopyrightText: 2026 Baptiste Legouix
# SPDX-License-Identifier: AGPL-3.0-or-later

set -euo pipefail

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo_root="$(cd "${script_dir}/../.." && pwd)"
geometry_file="${script_dir}/inductor.geo"
model_data_file="${script_dir}/inductor_data.geo"
problem_file="${SIMILIE_ONELAB_PROBLEM_FILE:-${script_dir}/inductor.silpro}"
getdp_problem_file="${SIMILIE_GETDP_PROBLEM_FILE:-${script_dir}/getdp_ref/inductor.pro}"
output_dir="$(pwd)"
model_dimension=2
use_bool_test=0
physics_mode=""
use_matrix_free=""
open_cascade_model=0
solver="similie"

gmsh_executable="${GMSH_EXECUTABLE:-gmsh}"
getdp_executable="${GETDP_EXECUTABLE:-getdp}"
build_dir="${SIMILIE_ONELAB_BUILD_DIR:-${repo_root}/build}"
onelab_client="${SIMILIE_ONELAB_BINARY:-${build_dir}/onelab_interface/similie_onelab}"
mesh_file="${SIMILIE_ONELAB_MESH_FILE:-${output_dir}/inductor.msh}"
result_file="${SIMILIE_ONELAB_RESULT_FILE:-${output_dir}/similie_magnetostatics_inputs.pos}"
paraview_h5_file="${SIMILIE_PARAVIEW_H5_FILE:-${output_dir}/inductor.h5}"
paraview_xmf_file="${SIMILIE_PARAVIEW_XMF_FILE:-${output_dir}/inductor.xmf}"
paraview_export_script="${script_dir}/export_paraview_results.py"
mesh_output_dir="$(dirname "${mesh_file}")"
direct_h5_file="${mesh_output_dir}/similie_linear_magnetostatics.h5"
default_result_file="${mesh_output_dir}/similie_magnetostatics_inputs.pos"
legacy_result_file="${mesh_output_dir}/similie_linear_magnetostatics_inputs.pos"

if [[ ! -f "${geometry_file}" ]]; then
    echo "missing inductor geometry file: ${geometry_file}" >&2
    exit 1
fi

if [[ ! -f "${model_data_file}" ]]; then
    echo "missing inductor model data file: ${model_data_file}" >&2
    exit 1
fi

if ! command -v "${gmsh_executable}" >/dev/null 2>&1; then
    echo "gmsh executable not found: ${gmsh_executable}" >&2
    echo "set GMSH_EXECUTABLE if gmsh is installed under a different name or path" >&2
    exit 1
fi

gmsh_args=()
for arg in "$@"; do
    case "${arg}" in
        --solver=similie|--similie)
            solver="similie"
            ;;
        --solver=getdp|--solver=gmsh|--getdp|--gmsh)
            solver="getdp"
            ;;
        --dim=2)
            model_dimension=2
            ;;
        --dim=3)
            model_dimension=3
            ;;
        --bool)
            use_bool_test=1
            model_dimension=3
            open_cascade_model=1
            ;;
        --linear)
            physics_mode="LinearMagnetostatics"
            ;;
        --nonlinear)
            physics_mode="NonLinearMagnetostatics"
            ;;
        --matrix-free)
            use_matrix_free=1
            ;;
        --assembled-matrix)
            use_matrix_free=0
            ;;
        *)
            gmsh_args+=("${arg}")
            ;;
    esac
done

if [[ "${solver}" == "similie" ]]; then
    if [[ ! -f "${problem_file}" ]]; then
        echo "missing SimiLie .silpro problem file: ${problem_file}" >&2
        exit 1
    fi

    if [[ ! -x "${onelab_client}" ]]; then
        echo "missing SimiLie ONELAB client executable: ${onelab_client}" >&2
        echo "build the project first, e.g. in ${build_dir}" >&2
        exit 1
    fi

    if [[ ! -f "${paraview_export_script}" ]]; then
        echo "missing Paraview export script: ${paraview_export_script}" >&2
        exit 1
    fi
else
    if [[ ! -f "${getdp_problem_file}" ]]; then
        echo "missing GetDP reference problem file: ${getdp_problem_file}" >&2
        exit 1
    fi

    if ! command -v "${getdp_executable}" >/dev/null 2>&1; then
        echo "getdp executable not found: ${getdp_executable}" >&2
        echo "set GETDP_EXECUTABLE if getdp is installed under a different name or path" >&2
        exit 1
    fi
fi

case "${model_dimension}" in
    2)
        gmsh_mesh_dimension=2
        fe_model_dimension=0
        ;;
    3)
        gmsh_mesh_dimension=3
        fe_model_dimension=1
        ;;
    *)
        echo "unsupported model dimension: ${model_dimension}" >&2
        echo "use --dim=2 or --dim=3" >&2
        exit 1
        ;;
esac
if [[ "${model_dimension}" -eq 2 ]]; then
    getdp_l_rel_tolerance="${SIMILIE_ONELAB_GETDP_L_REL_TOLERANCE:-0.03}"
else
    getdp_l_rel_tolerance="${SIMILIE_ONELAB_GETDP_L_REL_TOLERANCE:-0.05}"
fi

getdp_solver_args=()
if [[ "${model_dimension}" -eq 3 ]]; then
    # Avoid the Coulomb saddle-point system's ILUTP breakdown in the 3D reference.
    # The tree-cotree gauge removes the gradient nullspace; extra fill is needed
    # for the high-permeability core.
    getdp_solver_args=(-setnumber Flag_GaugeType 0 -Nb_Fill 600)
fi

rm -f "${mesh_file}" "${result_file}" "${paraview_h5_file}" "${paraview_xmf_file}" "${direct_h5_file}"

if [[ "${solver}" == "getdp" ]]; then
    getdp_flag_nl=1
    if [[ "${physics_mode}" == "LinearMagnetostatics" ]]; then
        getdp_flag_nl=0
    elif [[ "${physics_mode}" == "NonLinearMagnetostatics" ]]; then
        getdp_flag_nl=1
    fi

    "${gmsh_executable}" \
        "-${gmsh_mesh_dimension}" \
        -nopopup \
        -v 3 \
        -format msh2 \
        -o "${mesh_file}" \
        -setnumber "Input/00FE model" "${fe_model_dimension}" \
        -setnumber "Input/00OpenCASCADE model?" "${open_cascade_model}" \
        "${geometry_file}" \
        "${gmsh_args[@]}"

    "${getdp_executable}" \
        "${getdp_problem_file}" \
        -msh "${mesh_file}" \
        -name "${output_dir}/inductor" \
        -solver "${script_dir}/getdp_ref/solver.par" \
        "${getdp_solver_args[@]}" \
        -setstring "GetDPOutputDir" "${output_dir}/res${model_dimension}d" \
        -setnumber "Input/00FE model" "${fe_model_dimension}" \
        -setnumber "Input/00OpenCASCADE model?" "${open_cascade_model}" \
        -setnumber "Flag_3Dmodel" "${fe_model_dimension}" \
        -setnumber "Flag_boolean" "${open_cascade_model}" \
        -setnumber "Flag_NL" "${getdp_flag_nl}" \
        -solve Analysis \
        -v2
    exit 0
fi

control_file="$(mktemp "${script_dir}/.run_similie_onelab_XXXXXX.geo")"
log_file="$(mktemp "${TMPDIR:-/tmp}/run_similie_onelab_XXXXXX.log")"
effective_problem_file="${problem_file}"
patched_problem_file=""
getdp_output_dir=""
getdp_log_file=""
if [[ -n "${physics_mode}" || -n "${use_matrix_free}" ]]; then
    patched_problem_file="$(mktemp "${script_dir}/.run_similie_onelab_XXXXXX.silpro")"
    sed_expressions=()
    if [[ -n "${physics_mode}" ]]; then
        sed_expressions+=(
            -e "s/^[[:space:]]*Physics[[:space:]].*;/  Physics ${physics_mode};/"
        )
    fi
    if [[ -n "${use_matrix_free}" ]]; then
        sed_expressions+=(
            -e "s/^[[:space:]]*UseMatrixFree[[:space:]].*;/  UseMatrixFree ${use_matrix_free};/"
        )
    fi
    sed \
        "${sed_expressions[@]}" \
        "${problem_file}" > "${patched_problem_file}"
    effective_problem_file="${patched_problem_file}"
fi
cleanup() {
    rm -f "${control_file}" "${patched_problem_file}" "${log_file}" "${getdp_log_file}"
    if [[ -n "${getdp_output_dir}" && -d "${getdp_output_dir}" ]]; then
        rm -rf "${getdp_output_dir}"
    fi
}
trap cleanup EXIT

cat > "${control_file}" <<EOF
Mesh ${gmsh_mesh_dimension};
OnelabRun("SimiLie", "${onelab_client}");
EOF

# Separate sockets for jobs sharing HOME and allow for cold CUDA startup.
socket_id="${control_file%.geo}"
"${gmsh_executable}" \
    -setnumber Solver.Timeout 120 \
    -setstring Solver.SocketName ".gmshsock-${socket_id##*_}-" \
    -parse_and_exit \
    -nopopup \
    -v 3 \
    -setnumber General.Terminal 1 \
    -setnumber Mesh.Binary 0 \
    -setnumber Mesh.MshFileVersion 2.2 \
    -setnumber "Input/00FE model" "${fe_model_dimension}" \
    -setnumber "Input/00OpenCASCADE model?" "${open_cascade_model}" \
    -setstring "0Modules/SimiLie/0Control/Problem file" "${effective_problem_file}" \
    -setstring "0Modules/SimiLie/0Control/Mesh file" "${mesh_file}" \
    "${geometry_file}" \
    "${control_file}" \
    "${gmsh_args[@]}" \
    2>&1 \
    | sed -u '/^Info[[:space:]]*: SimiLie -[[:space:]]*$/d' \
    | tee "${log_file}"

# Gmsh can exit successfully after an ONELAB client error. Require a
# completed solve in this invocation before reading any existing output.
if ! grep -q 'SimiLie solver diagnostics:' "${log_file}"; then
    echo "Missing SimiLie inductor solver diagnostics" >&2
    exit 1
fi

actual_result_file="${result_file}"
if [[ ! -f "${actual_result_file}" ]]; then
    if [[ -f "${default_result_file}" ]]; then
        actual_result_file="${default_result_file}"
    elif [[ -f "${legacy_result_file}" ]]; then
        actual_result_file="${legacy_result_file}"
    fi
fi

python3 "${paraview_export_script}" \
    --mesh "${mesh_file}" \
    --input-fields-pos "${actual_result_file}" \
    --h5-output "${paraview_h5_file}" \
    --xmf-output "${paraview_xmf_file}"

assert_example_results=0
if [[ -f "${build_dir}/CMakeCache.txt" ]] && grep -Fqx \
    "SIMILIE_ASSERT_EXAMPLE_RESULTS_CORRECTNESS:BOOL=ON" \
    "${build_dir}/CMakeCache.txt"; then
    assert_example_results=1
fi

if [[ "${assert_example_results}" -eq 0 ]]; then
    exit 0
fi

if [[ ! -f "${getdp_problem_file}" ]]; then
    echo "missing GetDP reference problem file: ${getdp_problem_file}" >&2
    exit 1
fi
if ! command -v "${getdp_executable}" >/dev/null 2>&1; then
    echo "getdp executable not found: ${getdp_executable}" >&2
    exit 1
fi

getdp_flag_nl=1
if grep -Eq \
    '^[[:space:]]*Physics[[:space:]]+LinearMagnetostatics[[:space:]]*;' \
    "${effective_problem_file}"; then
    getdp_flag_nl=0
fi
getdp_output_dir="$(mktemp -d "${TMPDIR:-/tmp}/similie_inductor_getdp_XXXXXX")"
getdp_log_file="$(mktemp "${TMPDIR:-/tmp}/similie_inductor_getdp_XXXXXX.log")"
if ! "${getdp_executable}" \
    "${getdp_problem_file}" \
    -msh "${mesh_file}" \
    -name "${getdp_output_dir}/inductor" \
    -solver "${script_dir}/getdp_ref/solver.par" \
    "${getdp_solver_args[@]}" \
    -setstring "GetDPOutputDir" "${getdp_output_dir}" \
    -setnumber "Input/00FE model" "${fe_model_dimension}" \
    -setnumber "Input/00OpenCASCADE model?" "${open_cascade_model}" \
    -setnumber "Flag_3Dmodel" "${fe_model_dimension}" \
    -setnumber "Flag_boolean" "${open_cascade_model}" \
    -setnumber "Flag_NL" "${getdp_flag_nl}" \
    -solve Analysis \
    -v2 \
    >"${getdp_log_file}" 2>&1; then
    cat "${getdp_log_file}" >&2
    echo "GetDP reference solve failed" >&2
    exit 1
fi

python3 - \
    "${log_file}" \
    "${mesh_file}" \
    "${model_data_file}" \
    "${getdp_output_dir}/InductanceF.dat" \
    "${getdp_output_dir}/InductanceE.dat" \
    "${model_dimension}" \
    "${getdp_l_rel_tolerance}" <<'PY'
import math
import re
import sys
from array import array
from pathlib import Path


def parse_airgap_tag(inductor_data_geo: Path) -> int:
    pattern = re.compile(r"^AIRGAP\s*=\s*(\d+);")
    for raw_line in inductor_data_geo.read_text().splitlines():
        match = pattern.match(raw_line.strip())
        if match:
            return int(match.group(1))
    raise RuntimeError("failed to locate AIRGAP tag in inductor_data.geo")


def parse_log(log_file: Path) -> tuple[float, float, float, float]:
    symmetry_pattern = re.compile(r"SymmetryFactor=([0-9.eE+-]+)")
    turns_pattern = re.compile(r"N=([0-9.eE+-]+)")
    length_z_pattern = re.compile(r"Lz=([0-9.eE+-]+)\s+m")
    inductance_pattern = re.compile(r"L=([0-9.eE+-]+)\s+H")
    symmetry_factor = None
    num_turns = None
    length_z = None
    numerical_l = None
    for raw_line in log_file.read_text().splitlines():
        if symmetry_factor is None:
            match = symmetry_pattern.search(raw_line)
            if match:
                symmetry_factor = float(match.group(1))
        if num_turns is None:
            match = turns_pattern.search(raw_line)
            if match:
                num_turns = float(match.group(1))
        if length_z is None:
            match = length_z_pattern.search(raw_line)
            if match:
                length_z = float(match.group(1))
        if numerical_l is None:
            match = inductance_pattern.search(raw_line)
            if match:
                numerical_l = float(match.group(1))
    if symmetry_factor is None:
        raise RuntimeError("failed to parse SymmetryFactor from ONELAB log")
    if num_turns is None:
        raise RuntimeError("failed to parse number of turns from ONELAB log")
    if length_z is None:
        raise RuntimeError("failed to parse length_z from ONELAB log")
    if numerical_l is None:
        raise RuntimeError("failed to parse numerical inductance from ONELAB log")
    return symmetry_factor, num_turns, length_z, numerical_l


def parse_getdp_inductance(inductance_file: Path) -> float:
    rows = [line.split() for line in inductance_file.read_text().splitlines() if line.strip()]
    if not rows or len(rows[-1]) < 2:
        raise RuntimeError(f"invalid GetDP inductance data in {inductance_file}")
    # The GetDP post-operation reports inductance in mH.
    return float(rows[-1][-1]) * 1.0e-3


def parse_mesh_airgap_geometry(
    mesh_file: Path, airgap_tag: int, logged_length_z: float
) -> tuple[float, float, float]:
    with mesh_file.open() as stream:
        for line in stream:
            if line.strip() == "$Nodes":
                break
        else:
            raise RuntimeError("missing $Nodes section in mesh file")
        node_count = int(next(stream).strip())
        xs = array("d", [0.0]) * (node_count + 1)
        ys = array("d", [0.0]) * (node_count + 1)
        zs = array("d", [0.0]) * (node_count + 1)
        for _ in range(node_count):
            tag_str, x_str, y_str, z_str = next(stream).split()
            tag = int(tag_str)
            xs[tag] = float(x_str)
            ys[tag] = float(y_str)
            zs[tag] = float(z_str)
        for line in stream:
            if line.strip() == "$Elements":
                break
        else:
            raise RuntimeError("missing $Elements section in mesh file")
        element_count = int(next(stream).strip())
        airgap_cells: list[tuple[float, float, float]] = []
        for _ in range(element_count):
            parts = next(stream).split()
            element_type = int(parts[1])
            if element_type not in (3, 5, 6):
                continue
            num_tags = int(parts[2])
            physical_tag = int(parts[3]) if num_tags > 0 else 0
            if physical_tag != airgap_tag:
                continue
            node_count_for_element = {3: 4, 5: 8, 6: 6}[element_type]
            node_tags = [int(value) for value in parts[3 + num_tags : 3 + num_tags + node_count_for_element]]
            y_values = [ys[tag] for tag in node_tags]
            top = max(y_values)
            if element_type == 3:
                x_values = [xs[tag] for tag in node_tags]
                area = (max(x_values) - min(x_values)) * logged_length_z
            else:
                # The prism and hex end faces follow Gmsh's cyclic order.
                face = [t for t in node_tags if abs(ys[t] - top) < 1.e-12]
                if len(face) not in (3, 4):
                    raise RuntimeError("expected an extruded triangular or quadrilateral gap face")
                area = 0.5 * abs(sum(
                    xs[t] * zs[face[i - 1]] - zs[t] * xs[face[i - 1]]
                    for i, t in enumerate(face)
                ))
            airgap_cells.append((min(y_values), top, area))
    if not airgap_cells:
        raise RuntimeError("failed to locate any AIRGAP cells in mesh file")
    top_y = max(top for _, top, _ in airgap_cells)
    gap_length = top_y - min(bottom for bottom, _, _ in airgap_cells)
    upper_surface_measure = sum(
        area for _, top, area in airgap_cells if abs(top - top_y) < 1.e-12
    )
    return upper_surface_measure, gap_length, logged_length_z


log_file = Path(sys.argv[1])
mesh_file = Path(sys.argv[2])
inductor_data_geo = Path(sys.argv[3])
getdp_flux_inductance_file = Path(sys.argv[4])
getdp_energy_inductance_file = Path(sys.argv[5])
model_dimension = int(sys.argv[6])
relative_tolerance = float(sys.argv[7])

symmetry_factor, num_turns, logged_length_z, similie_logged_l = parse_log(log_file)
getdp_flux_l = parse_getdp_inductance(getdp_flux_inductance_file)
getdp_energy_l = parse_getdp_inductance(getdp_energy_inductance_file)
getdp_l = getdp_flux_l if model_dimension == 2 else getdp_energy_l
if getdp_l == 0.0:
    reference = "flux" if model_dimension == 2 else "magnetic energy"
    raise RuntimeError(f"GetDP returned zero {reference} inductance")
airgap_tag = parse_airgap_tag(inductor_data_geo)
surface_measure, gap_length, length_z = parse_mesh_airgap_geometry(
    mesh_file, airgap_tag, logged_length_z
)
mu0 = 4.0e-7 * math.pi
# Both solvers use winding flux linkage in 2D and the integral of B.H / I^2 in 3D.
# GetDP's post-processing additionally restores the inherited symmetry copies.
similie_l = similie_logged_l * symmetry_factor
# AIRGAP covers the entire central pole of the full device. With zero core
# reluctance, its reluctance is g/(mu0*S); the two return legs are not extra
# parallel air gaps (they are tagged ECORE). Do not count this area twice.
analytical_l = mu0 * surface_measure * num_turns**2 / gap_length
similie_getdp_relative_error = abs(similie_l - getdp_l) / abs(getdp_l)
getdp_analytical_relative_error = abs(getdp_l - analytical_l) / abs(analytical_l)
similie_analytical_relative_error = abs(similie_l - analytical_l) / abs(analytical_l)

print(
    "Inductance comparison:"
    f" SimiLie={similie_l:.9e} H,"
    f" GetDP reference={getdp_l:.9e} H,"
    f" relative error={similie_getdp_relative_error:.3%}"
)
print(
    "GetDP inductance diagnostics:"
    f" flux={getdp_flux_l:.9e} H,"
    f" magnetic energy={getdp_energy_l:.9e} H,"
    f" selected={'flux' if model_dimension == 2 else 'magnetic energy'}"
)
print(
    "Analytical air-gap estimate converted to conventional coil inductance:"
    f" analytical={analytical_l:.9e} H"
    f" (mu0*S*N^2/l, full gap S={surface_measure:.9e} m^2,"
    f" l={gap_length:.9e} m, Lz={length_z:.9e} m, N={num_turns:.9e},"
    f" inherited SymmetryFactor={symmetry_factor:.9e})"
)
print(
    "Informational analytical errors:"
    f" GetDP={getdp_analytical_relative_error:.3%},"
    f" SimiLie={similie_analytical_relative_error:.3%}"
)

if similie_getdp_relative_error > relative_tolerance:
    raise SystemExit(
        "SimiLie/GetDP inductance check failed: "
        f"relative error {similie_getdp_relative_error:.3%} "
        f"exceeds tolerance {relative_tolerance:.3%}"
    )
PY
