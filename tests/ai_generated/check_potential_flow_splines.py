# SPDX-FileCopyrightText: 2026 Baptiste Legouix
# SPDX-License-Identifier: AGPL-3.0-or-later
# // AI-GENERATED

"""Verify both traces of the reconstructed gradient in the Gmsh potential-flow view."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(
    0, str(Path(__file__).resolve().parents[2] / "examples/onelab_potential_flow")
)
from check_fields import read_field


def check_traces(field, velocity, ends):
    # Evaluate the chain rule v . dx/ds = dphi/ds on both edges of
    # every cell, fitting the nodal map and potential independently.
    start = 0
    for end in ends:
        n = end - start
        # Independently solve the extended cardinal collocation system
        # at the Greville points of this entire smooth segment.
        nodes = np.sort(np.r_[np.arange(n - 1), 1 / 3, n - 2 - 1 / 3])
        delta = nodes[:, None] - np.arange(-1, n)
        a = np.maximum(2 - np.abs(delta), 0)
        b = np.maximum(1 - np.abs(delta), 0)
        collocation = (a**3 - 4 * b**3) / 6
        derivative = -np.sign(delta) * (a**2 - 4 * b**2) / 2
        differentiation = np.linalg.solve(collocation.T, derivative.T).T
        block = field[start:end]
        values = np.concatenate((block[:, :, 0], block[-1:, :, 1]))
        slopes = np.einsum("ab,b...->a...", differentiation, values)
        for offset in (0, 1):
            tangent = slopes[offset : offset + n]
            v = velocity[start:end, :, offset]
            np.testing.assert_allclose(
                np.sum(v * tangent[..., :2], axis=-1),
                tangent[..., 2],
                rtol=1e-8,
                atol=1e-9,
            )
        start = end


def check(path, airfoil):
    xy, phi = read_field(path, sort=False)
    points, velocity = read_field(path, "VQ", 3, "SimiLie velocity", sort=False)
    corners, pressure = read_field(path, view="SimiLie pressure difference", sort=False)
    np.testing.assert_allclose(points, xy)
    np.testing.assert_allclose(corners, xy)
    np.testing.assert_allclose(velocity[:, :, 2], 0)
    np.testing.assert_allclose(
        pressure, -0.5 * 1.225 * np.sum(velocity**2, axis=2), atol=1e-6
    )
    # magnus.geo has four ring patches and two equal subdivisions per
    # outer side. The two upstream halves share a boundary law.
    nr = np.flatnonzero(np.any(xy[1:, 0] != xy[:-1, 3], axis=1))[0] + 1
    n = len(xy) // nr
    assert n % 8 == 0
    data = np.concatenate((xy, phi[..., None]), axis=2).reshape(n, nr, 4, 3)
    v = velocity.reshape(n, nr, 4, 3)[..., :2]
    # The airfoil has a trailing-edge break at the first exported vertex.
    # The cylinder is smooth across that seam. Start at the first box
    # corner so the two downstream halves form a single spline interval.
    ends = np.array([1, 2, 3, 5, 6, 7, 8]) * n // 8
    if not airfoil:
        data = np.roll(data, -(n // 8), axis=0)
        v = np.roll(v, -(n // 8), axis=0)
        ends = np.array([1, 2, 4, 5, 6, 8]) * n // 8
    for left, right in [(0, 1), (3, 2)]:
        check_traces(
            data[:, :, [left, right]],
            v[:, :, [left, right]],
            ends,
        )
    for bottom, top in [(0, 3), (1, 2)]:
        check_traces(
            data[:, :, [bottom, top]].swapaxes(0, 1),
            v[:, :, [bottom, top]].swapaxes(0, 1),
            [nr],
        )


if __name__ == "__main__":
    check(sys.argv[1], airfoil=bool(int(sys.argv[2])))
