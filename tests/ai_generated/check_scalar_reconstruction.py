# SPDX-FileCopyrightText: 2026 Baptiste Legouix
# SPDX-License-Identifier: AGPL-3.0-or-later
# // AI-GENERATED

"""Compare the evolved field's divergence with independent Cartesian stencils."""

import sys

import h5py
import numpy as np


def greville_coefficients(field):
    # Independent cardinal B-spline collocation with one extra sample at
    # either end. Extrapolate neither field nor derivative outside the grid.
    n = len(field)
    points = np.sort(np.r_[np.arange(n), 1 / 3, n - 1 - 1 / 3])
    distance = np.abs(points[:, None] - np.arange(-1, n + 1))
    collocation = (
        np.maximum(2 - distance, 0) ** 3 - 4 * np.maximum(1 - distance, 0) ** 3
    ) / 6
    samples = np.empty((n + 2, field.shape[1]))
    samples[2:-2] = field[1:-1]
    samples[0], samples[-1] = field[0], field[-1]
    weights = np.array([40, 60, -24, 5]) / 81
    samples[1] = weights @ field[:4]
    samples[-2] = weights @ field[:-5:-1]
    return np.linalg.solve(collocation, samples)


def cubic_divergence(field, spacing):
    coefficients = greville_coefficients(greville_coefficients(field).T).T
    # Difference of midpoint derivatives and integral over a transverse
    # dual edge, both acting on cardinal spline coefficients.
    normal = np.array([-1, -4, 10, -4, -1]) / 8
    transverse = np.array([1, 76, 230, 76, 1]) / 384
    kernel = (
        np.outer(normal, transverse) / spacing[0] ** 2
        + np.outer(transverse, normal) / spacing[1] ** 2
    )
    windows = np.lib.stride_tricks.sliding_window_view(coefficients, (5, 5))
    return np.einsum("ijkl,kl->ij", windows, kernel)


def derivative(field, axis, method, order):
    second = -np.diff(field, 2, axis=axis)
    # Transverse dual-edge mean of the two linear traces, corrected by
    # the curvature of each incident quadratic macro-element when present.
    values = np.moveaxis(second, 1 - axis, 0)
    if method == "cell-local-constant-form":
        return np.moveaxis(values[1:-1], 0, 1 - axis)
    curvature = np.diff(values, 2, axis=0)
    mean = values[1:-1] + curvature / 8
    if order == "2":
        corrections = np.repeat(curvature[::2], 2, axis=0)
        if len(corrections) < len(values) - 1:
            corrections = np.vstack((corrections, np.zeros_like(values[:1])))
        mean -= (corrections[:-1] + corrections[1:]) / 24
    return np.moveaxis(mean, 0, 1 - axis)


def initial_negative_laplacian(positions, dt):
    """Differentiate the two initial Gaussian packets after the first half drift."""
    x, y = positions.transpose(2, 0, 1)
    u = x + 3.5
    k = 150 / np.sqrt(3)
    omega = 2 * k
    # Moving packet exp(-2 r²) * f(u), including its temporal moment.
    a = 1 + dt * u
    b = -dt * omega / 2
    sine, cosine = np.sin(k * u), np.cos(k * u)
    f = a * sine + b * cosine
    df = dt * sine + k * (a * cosine - b * sine)
    ddf = 2 * dt * k * cosine - k**2 * f
    r2 = u**2 + y**2
    moving = np.exp(-2 * r2) * ((8 - 16 * r2) * f + 8 * u * df - ddf)
    r2 = x**2 + (y + 0.5) ** 2
    return moving + np.sqrt(1.264) * np.exp(-2 * r2) * (8 - 16 * r2)


def feec_matrices(n, method, order, mass_quadrature="gauss-legendre"):
    """Assemble independent 1D stiffness and mass matrices on the unit grid."""
    mass = np.zeros((n, n))
    stiffness = np.zeros_like(mass)
    points, weights = np.polynomial.legendre.leggauss(4)
    if method == "splines" and order == "3":
        # Express cardinal splines in the original sample degrees of freedom.
        coefficients = greville_coefficients(np.eye(n))
        for t, w in zip((points + 1) / 2, weights / 2):
            x = np.arange(n - 1)[:, None] + t - np.arange(-1, n + 1)
            a = np.maximum(2 - np.abs(x), 0)
            b = np.maximum(1 - np.abs(x), 0)
            values = ((a**3 - 4 * b**3) / 6) @ coefficients
            gradients = (np.sign(x) * (4 * b**2 - a**2) / 2) @ coefficients
            mass += w * (values.T @ values)
            stiffness += w * (gradients.T @ gradients)
        return np.eye(n), np.linalg.solve(mass, stiffness)
    else:
        degree = int(order)
        for start in range(0, n - 1, degree):
            p = min(degree, n - 1 - start)
            span = slice(start, start + p + 1)
            if p == 2:
                mass[span, span] += np.array([[4, 2, -1], [2, 16, 2], [-1, 2, 4]]) / 15
                stiffness[span, span] += (
                    np.array([[7, -8, 1], [-8, 16, -8], [1, -8, 7]]) / 6
                )
            else:
                mass[span, span] += np.array([[2, 1], [1, 2]]) / 6
                stiffness[span, span] += np.array([[1, -1], [-1, 1]])
        if method == "splines" or (
            order == "2" and mass_quadrature == "gauss-legendre"
        ):
            return np.eye(n), np.linalg.solve(mass, stiffness)
        lumped = mass.sum(axis=1)
    return mass / lumped[:, None], stiffness / lumped[:, None]


def check(
    path,
    method,
    order,
    formulation="StrongFormulation",
    iterations=None,
    mass_quadrature="gauss-legendre",
):
    with h5py.File(path) as output:
        if iterations is not None:
            assert output["potential"].shape == (
                (int(iterations) + 99) // 100,
                1000,
                1000,
            )
        matrices = None
        if formulation == "FEEC" and method in ("lagrange", "splines"):
            matrices = feec_matrices(
                output["potential"].shape[1], method, order, mass_quadrature
            )
        for name, dataset in output.items():
            if not np.isfinite(dataset[:]).all():
                raise ValueError(f"Nonfinite {name}")
        # A midpoint kick is bracketed by two half drifts. Undo the
        # second drift to recover the exact input of the spatial operator.
        dt = output["time"][1] / 100
        positions = output["position"][:]
        exact = initial_negative_laplacian(positions, dt)[3:-3, 3:-3]
        numerical = output["minus_spatial_moments_div"][0, 3:-3, 3:-3]
        error = np.linalg.norm(numerical - exact) / np.linalg.norm(exact)
        name = method if method == "fourier" else f"{method} order {order}"
        print(f"{name} initial relative Laplacian error = {error:.6g}")
        limit = 0.11 if method == "splines" and order == "3" else 0.23
        if method == "fourier":
            limit = 0.001
        if error > limit:
            raise ValueError(f"Initial Laplacian error exceeds {limit}")
        for frame in (0, len(output["time"]) - 1):
            field = (
                output["potential"][frame] - dt / 2 * output["temporal_moment"][frame]
            )
            spacing = positions[1, 1] - positions[0, 0]
            if method == "fourier":
                # Include the seam. The Nyquist cosine has zero first
                # derivative at nodes but a nonzero second derivative.
                np.testing.assert_allclose(spacing * field.shape, 10.0)
                spectrum = np.fft.fftn(field)
                kx, ky = (
                    2 * np.pi * np.fft.fftfreq(n, d=h)
                    for n, h in zip(field.shape, spacing)
                )
                expected = np.fft.ifftn(
                    (kx[:, None] ** 2 + ky[None, :] ** 2) * spectrum
                ).real
                np.testing.assert_allclose(
                    output["minus_spatial_moments_div"][frame],
                    expected,
                    rtol=1e-9,
                    atol=1e-8,
                )
                for axis, wave in enumerate((kx[:, None], ky[None, :])):
                    derivative_values = np.fft.ifftn(1j * wave * spectrum).real
                    np.testing.assert_allclose(
                        output["spatial_moments"][frame, :, :, axis],
                        derivative_values,
                        rtol=1e-9,
                        atol=1e-10,
                    )
                continue
            if matrices is not None:
                mass, stiffness = matrices
                expected = (
                    stiffness @ field @ mass.T / spacing[0] ** 2
                    + mass @ field @ stiffness.T / spacing[1] ** 2
                )
                np.testing.assert_allclose(
                    output["minus_spatial_moments_div"][frame],
                    expected,
                    rtol=1e-8,
                    atol=1e-7,
                )
                continue
            if method == "splines" and order == "3":
                expected = cubic_divergence(field, spacing)
            else:
                expected = sum(
                    derivative(field, axis, method, order) / spacing[axis] ** 2
                    for axis in (0, 1)
                )
            actual = output["minus_spatial_moments_div"][frame, 1:-1, 1:-1]
            np.testing.assert_allclose(actual, expected, rtol=1e-8, atol=1e-7)


if __name__ == "__main__":
    check(*sys.argv[1:])
