// SPDX-FileCopyrightText: 2026 Baptiste Legouix
// SPDX-License-Identifier: AGPL-3.0-or-later
// AI-GENERATED

#pragma once

#include <stdexcept>
#include <string>

namespace taylor_green_vortex {
enum class Physics { Incompressible, Compressible };
enum class Transport { Ideal, Resistive };
enum class Coupling { HD, EHD, MHD, FMHD };

/** Independent benchmark choices. Ideal/resistive describes electromagnetic
 * transport, not the workshop's fixed viscosity or thermal conductivity.
 * \important This documentation is fully AI-generated.
 */
struct Configuration
{
    std::string basis = "constant";
    int order = 1;
    bool basis_selected = false, order_selected = false;
    bool mixed_feec = false, feec = false, formulation_selected = false;
    Physics fluid = Physics::Incompressible;
    Transport transport = Transport::Ideal;
    Coupling coupling = Coupling::HD;
    bool fluid_selected = false, transport_selected = false, coupling_selected = false;
    bool staged_laplacian = false, staged_codifferential = false,
         staged_discrete_hodge_star = false;
    bool staged_reduction = false, staged_reconstruction = false;
    bool staged_diagonal_reduction = false, staged_diagonal_reconstruction = false;
    bool diagonal_reduction = false, diagonal_reconstruction = false;
    bool levi_civita_continuous_hodge_star = false;
    bool weighted_levi_civita_discrete_hodge_star = false;
    bool staged_weighted_levi_civita_discrete_hodge_star = false;

    template <class Choice>
    static void select(Choice value, Choice& selected, bool& supplied, char const* group)
    {
        if (supplied && selected != value)
            throw std::runtime_error(std::string("Conflicting ") + group + " flags");
        selected = value;
        supplied = true;
    }
    bool direct_feec() const
    {
        return feec && !mixed_feec;
    }
    bool consume(std::string const& argument)
    {
        if (argument == "--strong-formulation" || argument == "--feec"
            || argument == "--feec-mixed") {
            bool const mixed = argument == "--feec-mixed";
            if (formulation_selected && mixed_feec != mixed)
                throw std::runtime_error("Conflicting formulation flags");
            select(argument != "--strong-formulation", feec, formulation_selected, "formulation");
            mixed_feec = mixed;
        } else if (argument.starts_with("--basis=") || argument.starts_with("--basis-function=")) {
            std::string name = argument.substr(argument.find('=') + 1);
            if (name == "spline")
                name = "splines";
            if (name == "cell-local-constant-form")
                name = "constant";
            select(name, basis, basis_selected, "basis");
        } else if (argument.starts_with("--order=")) {
            std::string const value = argument.substr(8);
            if (value.size() != 1 || value[0] < '1' || value[0] > '3')
                throw std::runtime_error("Expected --order=1, 2 or 3");
            select(value[0] - '0', order, order_selected, "order");
        } else if (argument == "--incompressible" || argument == "--physics=incompressible")
            select(Physics::Incompressible, fluid, fluid_selected, "fluid");
        else if (argument == "--compressible" || argument == "--physics=compressible")
            select(Physics::Compressible, fluid, fluid_selected, "fluid");
        else if (argument == "--ideal")
            select(Transport::Ideal, transport, transport_selected, "transport");
        else if (argument == "--resistive")
            select(Transport::Resistive, transport, transport_selected, "transport");
        else if (argument == "--hd")
            select(Coupling::HD, coupling, coupling_selected, "coupling");
        else if (argument == "--ehd")
            select(Coupling::EHD, coupling, coupling_selected, "coupling");
        else if (argument == "--mhd")
            select(Coupling::MHD, coupling, coupling_selected, "coupling");
        else if (argument == "--fmhd")
            select(Coupling::FMHD, coupling, coupling_selected, "coupling");
        else if (argument == "--staged-laplacian" || argument == "--staged")
            staged_laplacian = true;
        else if (argument == "--staged-codifferential")
            staged_codifferential = true;
        else if (argument == "--staged-discrete-hodge-star")
            staged_discrete_hodge_star = true;
        else if (argument == "--weighted-levi-civita-discrete-hodge-star")
            weighted_levi_civita_discrete_hodge_star = true;
        else if (argument == "--staged-weighted-levi-civita-discrete-hodge-star")
            staged_weighted_levi_civita_discrete_hodge_star = true;
        else if (argument == "--staged-reduction")
            staged_reduction = true;
        else if (argument == "--staged-reconstruction")
            staged_reconstruction = true;
        else if (argument == "--staged-diagonal-reduction")
            staged_reduction = staged_diagonal_reduction = true;
        else if (argument == "--staged-diagonal-reconstruction")
            staged_reconstruction = staged_diagonal_reconstruction = true;
        else if (argument == "--levi-civita-continuous-hodge-star")
            levi_civita_continuous_hodge_star = true;
        else if (argument == "--diagonal-reduction")
            diagonal_reduction = true;
        else if (argument == "--diagonal-reconstruction")
            diagonal_reconstruction = true;
        else
            return false;
        return true;
    }
    int reduction_mode() const
    {
        return staged_diagonal_reduction || (staged_reduction && diagonal_reduction)
                       ? 2
                       : (staged_reduction ? 1 : (diagonal_reduction ? 3 : 0));
    }
    int reconstruction_mode() const
    {
        return staged_diagonal_reconstruction || (staged_reconstruction && diagonal_reconstruction)
                       ? 2
                       : (staged_reconstruction ? 1 : (diagonal_reconstruction ? 3 : 0));
    }
    int laplacian_mode() const
    {
        if (staged_laplacian && weighted_levi_civita_discrete_hodge_star
            && levi_civita_continuous_hodge_star && diagonal_reduction && diagonal_reconstruction)
            return 36;
        if (staged_laplacian)
            return 33;
        if (staged_codifferential)
            return 37;
        if (staged_weighted_levi_civita_discrete_hodge_star)
            return 35;
        if (staged_discrete_hodge_star && levi_civita_continuous_hodge_star && diagonal_reduction
            && diagonal_reconstruction)
            return 38;
        if (staged_discrete_hodge_star)
            return 32;
        if (weighted_levi_civita_discrete_hodge_star)
            return 34;
        return (reduction_mode() + 4 * reconstruction_mode()) * 2
               + int(levi_civita_continuous_hodge_star);
    }
    std::string strategy_flags() const
    {
        std::string result;
        auto append = [&](bool selected, char const* flag) {
            if (selected) {
                if (!result.empty())
                    result += "+";
                result += flag;
            }
        };
        append(staged_laplacian, "--staged-laplacian");
        append(staged_codifferential, "--staged-codifferential");
        append(weighted_levi_civita_discrete_hodge_star,
               "--weighted-levi-civita-discrete-hodge-star");
        append(staged_weighted_levi_civita_discrete_hodge_star,
               "--staged-weighted-levi-civita-discrete-hodge-star");
        append(staged_discrete_hodge_star, "--staged-discrete-hodge-star");
        append(diagonal_reduction, "--diagonal-reduction");
        append(levi_civita_continuous_hodge_star, "--levi-civita-continuous-hodge-star");
        append(diagonal_reconstruction, "--diagonal-reconstruction");
        append(staged_reduction, "--staged-reduction");
        append(staged_reconstruction, "--staged-reconstruction");
        return result.empty() ? "default" : result;
    }
    std::string staging_name() const
    {
        std::string result;
        auto append = [&](bool selected, char const* name) {
            if (selected) {
                if (!result.empty())
                    result += "+";
                result += name;
            }
        };
        append(staged_laplacian, "laplacian");
        append(staged_codifferential, "codifferential");
        append(staged_weighted_levi_civita_discrete_hodge_star,
               "weighted-levi-civita-discrete-hodge-star");
        append(staged_discrete_hodge_star, "discrete-hodge-star");
        append(reduction_mode() == 1, "reduction");
        append(reduction_mode() == 2, "diagonal-reduction");
        append(reconstruction_mode() == 1, "reconstruction");
        append(reconstruction_mode() == 2, "diagonal-reconstruction");
        return result.empty() ? "none" : result;
    }

    std::string operator_name() const
    {
        return std::string(
                       weighted_levi_civita_discrete_hodge_star
                                       || staged_weighted_levi_civita_discrete_hodge_star
                               ? "weighted-levi-civita-discrete-hodge-star"
                               : (levi_civita_continuous_hodge_star ? "levi-civita"
                                                                    : "general-hodge-star"))
               + (diagonal_reduction || staged_diagonal_reduction ? "+diagonal-reduction"
                                                                  : "+general-reduction")
               + (diagonal_reconstruction || staged_diagonal_reconstruction
                          ? "+diagonal-reconstruction"
                          : "+general-reconstruction");
    }

    void validate() const
    {
        if (basis != "constant" && basis != "lagrange" && basis != "splines" && basis != "fourier")
            throw std::runtime_error("Expected --basis=constant, lagrange, splines or fourier");
        if (order != 1 && !(basis == "lagrange" && order == 2)
            && !(basis == "splines" && order == 3))
            throw std::runtime_error(
                    "Only Lagrange accepts order 2 and only splines accept order 3");
        if (staged_codifferential && !weighted_levi_civita_discrete_hodge_star)
            throw std::runtime_error(
                    "--staged-codifferential requires --weighted-levi-civita-discrete-hodge-star");
        if (coupling == Coupling::HD && transport == Transport::Resistive)
            throw std::runtime_error("--resistive requires --ehd, --mhd, or --fmhd");
    }
    std::string name() const
    {
        std::string const sector = coupling == Coupling::HD    ? "hd"
                                   : coupling == Coupling::EHD ? "ehd"
                                   : coupling == Coupling::MHD ? "mhd"
                                                               : "fmhd";
        return std::string(fluid == Physics::Compressible ? "compressible" : "incompressible") + "_"
               + (transport == Transport::Ideal ? "ideal" : "resistive") + "_" + sector;
    }
};
} // namespace taylor_green_vortex
