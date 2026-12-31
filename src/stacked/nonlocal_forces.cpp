/* This file is part of SIRIUS electronic structure library.
 *
 * Copyright (c), ETH Zurich.  All rights reserved.
 *
 * Please, refer to the LICENSE file in the root directory.
 * SPDX-License-Identifier: BSD-3-Clause
 */

/** \file nonlocal_forces.cpp
 *
 *  \brief Nonlocal part of forces and stress in one pass over the wave-functions.
 *
 *  This is the same sum as in add_k_point_contribution_nonlocal():
 *  \f[
 *    -2 {\rm Re} \sum_{n} f_n \sum_{ij} \langle \psi_n | \beta_j \rangle (D_{ij} - \epsilon_n Q_{ij})
 *      \langle \partial \beta_i | \psi_n \rangle
 *  \f]
 *  The projections \f$ \langle \beta | \psi \rangle \f$ are known from the band solver. The sum over bands
 *  \f$ W_i({\bf G}) = \sum_n z_{in} \psi_n({\bf G}) \f$ does not depend on the derivative and is done once for three
 *  components of the force and nine components of the stress. G-vectors are treated in blocks which fit in the cache.
 *
 *  The sum over bands is a product of large matrices and most of the work. The device computes it when it gives the
 *  wave-functions to the host; see prepare_band_sums().
 */

#include "beta_projectors/beta_projectors.hpp"
#include "context/simulation_context.hpp"
#include "potential/potential.hpp"
#include "stacked/crystal_bands_impl.hpp"

namespace sirius::stacked {

namespace {

using Impl = Crystal_bands::Impl;

/// Beta-projectors of atom types and their derivatives without the factor (-i)^l and the phase factor of the atom.
/** The derivative over the strain is -G_mu * d(G, xi, nu) - 1/2 delta_{mu,nu} b(G, xi). */
struct Beta_types
{
    /* first function of each atom type */
    std::vector<int> offset;
    /* sizes: number of G-vectors in a block, number of functions, blocks */
    int nb;
    mdarray<double, 4> f;

    Beta_types(Simulation_context const& ctx__, fft::Gvec const& gkvec__, int block_size__)
        : nb(block_size__)
    {
        auto& uc  = ctx__.unit_cell();
        int ngk   = gkvec__.count();
        int lmax  = uc.lmax();
        int lmmax = sf::lmmax(lmax);
        offset    = std::vector<int>(uc.num_atom_types() + 1, 0);
        for (int iat = 0; iat < uc.num_atom_types(); iat++) {
            offset[iat + 1] = offset[iat] + uc.atom_type(iat).mt_basis_size();
        }
        /* the last index: b, d_x, d_y, d_z */
        f = mdarray<double, 4>({nb, 4, offset.back(), (ngk + nb - 1) / nb});

        double const pref = fourpi / std::sqrt(uc.omega());
        #pragma omp parallel
        {
            std::vector<double> rlm(lmmax);
            mdarray<double, 2> drlm({lmmax, 3});
            #pragma omp for schedule(static)
            for (int ig = 0; ig < ngk; ig++) {
                auto g = gkvec__.gkvec_cart(gvec_index_t::local(ig));
                /* {r, theta, phi} */
                auto s         = r3::spherical_coordinates(g);
                double inv_len = (s[0] < 1e-10) ? 0 : 1.0 / s[0];
                sf::spherical_harmonics(lmax, s[1], s[2], rlm.data());
                sf::dRlm_dr(lmax, g, drlm);
                for (int iat = 0; iat < uc.num_atom_types(); iat++) {
                    auto& type = uc.atom_type(iat);
                    if (!type.mt_basis_size()) {
                        continue;
                    }
                    auto r0 = ctx__.ri().beta_->values(iat, s[0]);
                    auto r1 = ctx__.ri().beta_djl_->values(iat, s[0]);
                    for (int xi = 0; xi < type.mt_basis_size(); xi++) {
                        int lm    = type.indexb(xi).lm;
                        int idxrf = type.indexb(xi).idxrf;
                        auto* p   = &f(ig % nb, 0, offset[iat] + xi, ig / nb);
                        p[0]      = pref * r0(idxrf) * rlm[lm];
                        for (int x : {0, 1, 2}) {
                            p[nb * (1 + x)] = pref * (r0(idxrf) * drlm(lm, x) + r1(idxrf) * rlm[lm] * g[x] * inv_len);
                        }
                    }
                }
            }
        }
    }
};

/// Matrices z(i, n) = -2 f_n sum_j (D_ij - e_n Q_ij) <psi_n|beta_j>, transposed: the band is the first index.
void
band_weights(Impl const& c__, Potential const& potential__, int ik__, int ispn__, int n__, mdarray<complex_t, 2>& z__)
{
    auto& ctx = c__.ctx;
    auto& uc  = ctx.unit_cell();
    auto& kp  = *c__.k[ik__].kp;
    size_t np = c__.problem_size(ik__).np;
    auto becp = c__.becp_host.data() + c__.becp_offset(ik__, ispn__);
    /* D for spin up and down is d + b and d - b */
    double const sign = (ispn__ == 0) ? 1 : -1;
    int num_spins     = ctx.num_spins();

    std::vector<double> f(n__), e(n__);
    for (int j = 0; j < n__; j++) {
        f[j] = -2.0 * kp.band_occupancy(j, ispn__) * kp.weight();
        e[j] = kp.band_energy(j, ispn__);
    }

    #pragma omp parallel
    {
        std::vector<double> b;
        #pragma omp for schedule(static)
        for (int i = 0; i < static_cast<int>(c__.atom_beta.size()); i++) {
            auto const& at = c__.atom_beta[i];
            int ia     = at[0];
            int nbf    = at[2];
            auto& type = uc.atom(ia).type();
            auto& dm   = potential__.d_mtrx(ia);
            /* <psi|beta> with the band as the first index: real and imaginary parts */
            b.resize(2 * static_cast<size_t>(n__) * nbf);
            for (int j = 0; j < n__; j++) {
                for (int xi = 0; xi < nbf; xi++) {
                    auto v                    = becp[at[1] + xi + np * j];
                    b[2 * (j + n__ * xi)]     = v.real();
                    b[2 * (j + n__ * xi) + 1] = -v.imag();
                }
            }
            for (int xi1 = 0; xi1 < nbf; xi1++) {
                auto* z = reinterpret_cast<double*>(&z__(0, at[1] + xi1));
                std::fill(z, z + 2 * n__, 0.0);
                for (int xi2 = 0; xi2 < nbf; xi2++) {
                    double d = dm(xi1, xi2, 0);
                    if (num_spins == 2) {
                        d += sign * dm(xi1, xi2, 1);
                    }
                    if (type.indexb(xi1).lm == type.indexb(xi2).lm) {
                        d += type.d_mtrx_ion()(type.indexb(xi2).idxrf, type.indexb(xi1).idxrf);
                    }
                    double q = type.augment() ? ctx.augmentation_op(type.id()).q_mtrx(xi1, xi2) : 0;
                    if (d == 0 && q == 0) {
                        continue;
                    }
                    double const* bj = &b[2 * static_cast<size_t>(n__) * xi2];
                    #pragma omp simd
                    for (int j = 0; j < n__; j++) {
                        double w = f[j] * (d - e[j] * q);
                        z[2 * j] += w * bj[2 * j];
                        z[2 * j + 1] += w * bj[2 * j + 1];
                    }
                }
            }
        }
    }
}

/// True if nonlocal_forces_stress() can treat this crystal; the remaining cases are done by the normal code.
bool
is_supported(Simulation_context const& ctx__)
{
    if (ctx__.full_potential() || ctx__.gamma_point() || ctx__.num_mag_dims() == 3) {
        return false;
    }
    auto& uc = ctx__.unit_cell();
    int num_beta{0};
    for (int iat = 0; iat < uc.num_atom_types(); iat++) {
        if (uc.atom_type(iat).spin_orbit_coupling()) {
            return false;
        }
        num_beta += uc.atom_type(iat).mt_basis_size();
    }
    return num_beta > 0;
}

} // namespace

size_t
Crystal_bands::band_sums_bytes(Simulation_context const& ctx__, K_point_set const& kset__)
{
    if (!is_supported(ctx__)) {
        return 0;
    }
    size_t num_beta{0};
    for (int ia = 0; ia < ctx__.unit_cell().num_atoms(); ia++) {
        num_beta += ctx__.unit_cell().atom(ia).mt_basis_size();
    }
    size_t bytes{0};
    for (int ik = 0; ik < kset__.num_kpoints(); ik++) {
        bytes += (kset__.get<double>(ik)->num_gkvec() + ctx__.num_bands()) * num_beta * ctx__.num_spinors() *
                 sizeof(complex_t);
    }
    return bytes;
}

void
Crystal_bands::prepare_band_sums(Potential const& potential__)
{
    auto& c = *impl_;
    c.band_sums.clear();
    if (!is_supported(c.ctx) || c.becp_host.size() != c.becp_size()) {
        return;
    }
    for (int ik = 0; ik < static_cast<int>(c.k.size()); ik++) {
        for (int ispn = 0; ispn < c.num_spin_steps; ispn++) {
            Impl::Band_sum s;
            s.ik   = ik;
            s.ispn = ispn;
            s.n    = c.k[ik].kp->num_occupied_bands(ispn);
            if (!s.n) {
                continue;
            }
            s.z = mdarray<complex_t, 2>({s.n, c.num_beta});
            band_weights(c, potential__, ik, ispn, s.n, s.z);
            /* the thread of the device must not wait for the system, which gives the memory when it is written */
            s.w = mdarray<complex_t, 2>({c.k[ik].ngk, c.num_beta});
            #pragma omp parallel for schedule(static)
            for (int i = 0; i < c.num_beta; i++) {
                std::fill_n(&s.w(0, i), c.k[ik].ngk, complex_t(0));
            }
            c.band_sums.push_back(std::move(s));
        }
    }
}

/// W = psi * z on the device, many k-points in one call.
void
Crystal_bands::compute_band_sums()
{
    auto& c = *impl_;

    /* some columns of one matrix */
    struct Piece
    {
        Impl::Band_sum* s;
        int first;
        int num;
        size_t z_offset;
        size_t w_offset;
    };
    std::vector<Piece> pieces;
    size_t nz{0};
    size_t nw{0};

    auto run = [&]() {
        if (pieces.empty()) {
            return;
        }
        Device_array<complex_t> z(*c.backend, nz);
        Device_array<complex_t> w(*c.backend, nw);
        std::vector<Gemm_job> jobs;
        for (auto& p : pieces) {
            c.backend->copy_to_device(z.data() + p.z_offset, &p.s->z(0, p.first),
                                      static_cast<size_t>(p.s->n) * p.num * sizeof(complex_t));
            Gemm_job j;
            j.m   = c.k[p.s->ik].ngk;
            j.n   = p.num;
            j.k   = p.s->n;
            j.a   = c.psi_ptr(p.s->ik, p.s->ispn);
            j.lda = j.m;
            j.b   = z.data() + p.z_offset;
            j.ldb = j.k;
            j.c   = w.data() + p.w_offset;
            j.ldc = j.m;
            jobs.push_back(j);
        }
        c.backend->gemm(jobs);
        for (auto& p : pieces) {
            c.backend->copy_to_host(&p.s->w(0, p.first), w.data() + p.w_offset,
                                    static_cast<size_t>(c.k[p.s->ik].ngk) * p.num * sizeof(complex_t));
        }
        pieces.clear();
        nz = nw = 0;
    };

    /* the memory of the device belongs to the solver: take little, and less if there is not enough */
    for (size_t limit : {size_t(1) << 28, size_t(1) << 25}) {
        try {
            for (auto& s : c.band_sums) {
                size_t const ngk = c.k[s.ik].ngk;
                size_t const col = (ngk + s.n) * sizeof(complex_t);
                for (int first = 0; first < c.num_beta;) {
                    size_t const used = (nz + nw) * sizeof(complex_t);
                    size_t const room = used < limit ? (limit - used) / col : 0;
                    int const num     = static_cast<int>(std::min(room, static_cast<size_t>(c.num_beta - first)));
                    if (!num && !pieces.empty()) {
                        run();
                        continue;
                    }
                    pieces.push_back({&s, first, std::max(num, 1), nz, nw});
                    nz += static_cast<size_t>(s.n) * pieces.back().num;
                    nw += ngk * pieces.back().num;
                    first += pieces.back().num;
                }
            }
            run();
            return;
        } catch (std::bad_alloc const&) {
            pieces.clear();
            nz = nw = 0;
        }
    }
    /* the host does it */
    c.band_sums.clear();
}

bool
Crystal_bands::nonlocal_forces_stress(Potential const& potential__, mdarray<double, 2>& forces__,
                                      mdarray<double, 2>& stress__) const
{
    auto& c   = *impl_;
    auto& ctx = c.ctx;
    auto& uc  = ctx.unit_cell();
    if (!is_supported(ctx) || !c.num_beta || c.becp_host.size() != c.becp_size()) {
        return false;
    }

    int const nb{256};
    /* projectors which are treated together: the matrix product copies the wave-functions once for each group */
    int const max_group{192};

    forces__ = mdarray<double, 2>({3, uc.num_atoms()});
    stress__ = mdarray<double, 2>({9, uc.num_atoms()});
    forces__.zero();
    stress__.zero();

    /* groups of atoms: first and last element of atom_beta */
    std::vector<std::pair<int, int>> group;
    int group_size{0};
    for (int i = 0; i < static_cast<int>(c.atom_beta.size()); i++) {
        if (group.empty() || group_size + c.atom_beta[i][2] > max_group) {
            group.push_back({i, i});
            group_size = 0;
        }
        group.back().second = i + 1;
        group_size += c.atom_beta[i][2];
    }

    for (int ik = 0; ik < static_cast<int>(c.k.size()); ik++) {
        auto& kp = *c.k[ik].kp;
        auto& gk = kp.gkvec();
        int ngk  = gk.count();
        Beta_types beta(ctx, gk, nb);
        for (int ispn = 0; ispn < c.num_spin_steps; ispn++) {
            int n = kp.num_occupied_bands(ispn);
            if (!n) {
                continue;
            }
            /* the sums over bands from the device */
            mdarray<complex_t, 2> sums;
            for (auto& e : c.band_sums) {
                if (e.ik == ik && e.ispn == ispn && e.n == n) {
                    sums = std::move(e.w);
                    e.z  = mdarray<complex_t, 2>();
                    e.n  = 0;
                }
            }
            mdarray<complex_t, 2> z;
            if (!sums.size()) {
                z = mdarray<complex_t, 2>({n, c.num_beta});
                band_weights(c, potential__, ik, ispn, n, z);
            }
            auto const& psi = kp.spinor_wave_functions().pw_coeffs(wf::spin_index(ispn));

            /* One thread for each block, also inside of the matrix product: it is too small for several threads. The
             * parts of the blocks are added in their order, the result does not depend on the number of threads. */
            int const num_blocks = (ngk + nb - 1) / nb;
            mdarray<double, 3> sum({12, uc.num_atoms(), num_blocks});
            sum.zero();
            #pragma omp parallel
            {
                mdarray<complex_t, 2> w;
                if (!sums.size()) {
                    w = mdarray<complex_t, 2>({nb, std::max(max_group, uc.max_mt_basis_size())});
                }
                std::vector<double> buf(7 * nb);
                double* gx[3] = {&buf[0], &buf[nb], &buf[2 * nb]};
                double* re    = &buf[3 * nb];
                double* im    = &buf[4 * nb];
                double* u     = &buf[5 * nb];
                double* v     = &buf[6 * nb];

                #pragma omp for schedule(static)
                for (int ib = 0; ib < num_blocks; ib++) {
                    int ig0 = ib * nb;
                    int ng  = std::min(nb, ngk - ig0);
                    for (int i = 0; i < ng; i++) {
                        auto g = gk.gkvec_cart(gvec_index_t::local(ig0 + i));
                        for (int x : {0, 1, 2}) {
                            gx[x][i] = g[x];
                        }
                    }
                    for (auto& gr : group) {
                        int first = c.atom_beta[gr.first][1];
                        int nbeta = c.atom_beta[gr.second - 1][1] + c.atom_beta[gr.second - 1][2] - first;
                        if (!sums.size()) {
                            la::wrap(la::lib_t::blas)
                                    .gemm('N', 'N', ng, nbeta, n, &la::constant<complex_t>::one(),
                                          psi.at(memory_t::host, ig0, 0), psi.ld(), z.at(memory_t::host, 0, first),
                                          z.ld(), &la::constant<complex_t>::zero(), w.at(memory_t::host), w.ld());
                        }
                        for (int i = gr.first; i < gr.second; i++) {
                            int ia         = c.atom_beta[i][0];
                            auto& type     = uc.atom(ia).type();
                            auto const phk = std::exp(complex_t(0, twopi * dot(gk.vk(), uc.atom(ia).position())));
                            for (int ig = 0; ig < ng; ig++) {
                                auto p = ctx.gvec_phase_factor(gk.gvec(gvec_index_t::local(ig0 + ig)), ia) * phk;
                                re[ig] = p.real();
                                im[ig] = p.imag();
                            }
                            double fx{0}, fy{0}, fz{0};
                            double s[9] = {0, 0, 0, 0, 0, 0, 0, 0, 0};
                            for (int xi = 0; xi < c.atom_beta[i][2]; xi++) {
                                int const ibeta = c.atom_beta[i][1] + xi;
                                auto const* wi  = reinterpret_cast<double const*>(
                                        sums.size() ? &sums(ig0, ibeta) : &w(0, ibeta - first));
                                double const* b = &beta.f(0, 0, beta.offset[type.id()] + xi, ib);
                                /* multiply W with the phase factor and with i^l: the conjugated factors of <beta| are in
                                 * the plane-wave coefficients of the projector */
                                int l        = type.indexb(xi).am.l() % 4;
                                double cr[4] = {1, 0, -1, 0};
                                double ci[4] = {0, 1, 0, -1};
                                double a0 = cr[l], a1 = ci[l];
                                double diag{0}, f0{0}, f1{0}, f2{0};
                                #pragma omp simd reduction(+ : diag, f0, f1, f2)
                                for (int ig = 0; ig < ng; ig++) {
                                    double r = wi[2 * ig] * re[ig] - wi[2 * ig + 1] * im[ig];
                                    double q = wi[2 * ig] * im[ig] + wi[2 * ig + 1] * re[ig];
                                    u[ig]    = r * a0 - q * a1;
                                    v[ig]    = (r * a1 + q * a0) * b[ig];
                                    diag += u[ig] * b[ig];
                                    f0 += v[ig] * gx[0][ig];
                                    f1 += v[ig] * gx[1][ig];
                                    f2 += v[ig] * gx[2][ig];
                                }
                                fx -= f0;
                                fy -= f1;
                                fz -= f2;
                                for (int nu : {0, 1, 2}) {
                                    double const* d = b + nb * (1 + nu);
                                    double s0{0}, s1{0}, s2{0};
                                    #pragma omp simd reduction(+ : s0, s1, s2)
                                    for (int ig = 0; ig < ng; ig++) {
                                        double t = u[ig] * d[ig];
                                        s0 += t * gx[0][ig];
                                        s1 += t * gx[1][ig];
                                        s2 += t * gx[2][ig];
                                    }
                                    s[3 * nu] -= s0;
                                    s[3 * nu + 1] -= s1;
                                    s[3 * nu + 2] -= s2;
                                    s[3 * nu + nu] -= 0.5 * diag;
                                }
                            }
                            double* r = &sum(0, ia, ib);
                            r[0] += fx;
                            r[1] += fy;
                            r[2] += fz;
                            for (int j = 0; j < 9; j++) {
                                r[3 + j] += s[j];
                            }
                        }
                    }
                }
            }
            for (int ib = 0; ib < num_blocks; ib++) {
                for (int ia = 0; ia < uc.num_atoms(); ia++) {
                    for (int x : {0, 1, 2}) {
                        forces__(x, ia) += sum(x, ia, ib);
                    }
                    for (int j = 0; j < 9; j++) {
                        stress__(j, ia) += sum(3 + j, ia, ib);
                    }
                }
            }
        }
    }
    c.band_sums.clear();
    return true;
}

} // namespace sirius::stacked
