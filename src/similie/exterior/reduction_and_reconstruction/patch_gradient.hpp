// SPDX-FileCopyrightText: 2026 Baptiste Legouix
// SPDX-License-Identifier: AGPL-3.0-or-later
// AI-GENERATED

#pragma once

#include <similie/basis_function/patch.hpp>

namespace sil::exterior {

/** Tensor-product reconstruction of d phi on a mapped two-dimensional span.
 * \important This operator and documentation is fully AI-generated.
 * The nodal derivative is the incidence matrix followed by the compatible
 * edge basis. Apply it to both the field and the map to preserve affine
 * physical fields. Tangent lengths are included in the Jacobian.
 */
struct PatchGradient
{
    basis_function::Span x, y;
    int count() const
    {
        return (x.degree + 1) * (y.degree + 1);
    }
    int i(int a) const
    {
        return x.first + a % (x.degree + 1);
    }
    int j(int a) const
    {
        return y.first + a / (x.degree + 1);
    }

    template <class Field>
    double interpolate(Field const& field, int cell_i, int cell_j, double u, double v) const
    {
        auto const wx = x.weights(x.parameter(cell_i, u)), wy = y.weights(y.parameter(cell_j, v));
        double result = 0.;
        for (int a = 0; a < count(); ++a)
            result += wx.value[i(a) - x.first] * wy.value[j(a) - y.first] * field(i(a), j(a));
        return result;
    }

    struct Sample
    {
        std::array<std::array<double, 2>, 16> gradient {};
        double measure;
        // Rows of |det J| J^{-1}, the oriented measures of constant-coordinate cuts.
        std::array<std::array<double, 2>, 2> normal {};
    };

    // Restrict the tensor basis to a physical rectilinear cell. The
    // Greville spacing need not coincide with the physical spacing.
    Sample rectilinear(int cell_i, int cell_j, double dx, double dy, double u, double v) const
    {
        Sample sample {};
        auto const wx = x.weights(x.parameter(cell_i, u)), wy = y.weights(y.parameter(cell_j, v));
        double const du = (x.parameter(cell_i, 1.) - x.parameter(cell_i, 0.)) / dx;
        double const dv = (y.parameter(cell_j, 1.) - y.parameter(cell_j, 0.)) / dy;
        sample.measure = dx * dy;
        sample.normal = {{{dy, 0.}, {0., dx}}};
        for (int a = 0; a < count(); ++a) {
            int const m = i(a) - x.first, n = j(a) - y.first;
            sample.gradient[a]
                    = {du * wx.derivative[m] * wy.value[n], dv * wx.value[m] * wy.derivative[n]};
        }
        return sample;
    }

    template <class Position>
    Sample operator()(Position const& position, double u, double v) const
    {
        Sample sample {};
        auto const wx = x.weights(u), wy = y.weights(v);
        double xu = 0., xv = 0., yu = 0., yv = 0.;
        for (int a = 0; a < count(); ++a) {
            int const m = i(a) - x.first, n = j(a) - y.first;
            double const du = wx.derivative[m] * wy.value[n];
            double const dv = wx.value[m] * wy.derivative[n];
            auto const p = position(i(a), j(a));
            xu += du * p[0];
            xv += dv * p[0];
            yu += du * p[1];
            yv += dv * p[1];
            sample.gradient[a] = {du, dv};
        }
        double const det = xu * yv - xv * yu;
        if (!std::isfinite(det) || std::abs(det) < 1.e-30)
            throw std::runtime_error("Singular reconstructed patch");
        sample.measure = std::abs(det);
        double const orientation = det < 0. ? -1. : 1.;
        sample.normal
                = {{{orientation * yv, -orientation * xv}, {-orientation * yu, orientation * xu}}};
        for (int a = 0; a < count(); ++a) {
            auto const [du, dv] = sample.gradient[a];
            sample.gradient[a] = {(du * yv - dv * yu) / det, (dv * xu - du * xv) / det};
        }
        return sample;
    }

    template <class Position, class Integrand>
    void integrate(Position const& position, Integrand const& add) const
    {
        // Four Gauss points integrate products through degree six exactly
        // on affine spans, including the transverse cubic factors.
        constexpr double points[]
                = {.06943184420297371, .33000947820757187, .6699905217924281, .9305681557970262};
        constexpr double weights[]
                = {.17392742256872693, .32607257743127307, .32607257743127307, .17392742256872693};
        for (int k = 0; k < 4; ++k)
            for (int l = 0; l < 4; ++l) {
                Sample const s = (*this)(position, points[k], points[l]);
                add(s.gradient, s.measure * weights[k] * weights[l]);
            }
    }
};
} // namespace sil::exterior
