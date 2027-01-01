"""Proper-volume lapse slicing on Cartesian, refined, and symmetry-reduced grids."""

import itertools

import jax
import jax.numpy as jnp
import pytest

from JAX_BSSN.bssn.shift_and_lapse import compute_shift_advection, evolve_lapse
from JAX_BSSN.bssn.variables import BSSNParameters, BSSNVariables
from JAX_BSSN.cartoon.axisymmetry.evolution import compute_axisymmetric_rhs
from JAX_BSSN.cartoon.spherical_symmetry.evolution import compute_cartoon_rhs
from JAX_BSSN.evolution.spatial_derivatives import ko_dissipation
from JAX_BSSN.evolution.time_evolve import compute_bssn_rhs_with_matter, rk4_step
from JAX_BSSN.fmr import FMRHierarchySpec, FMRPatchSpec, fmr_stage, initialize_tiled_fmr
from JAX_BSSN.fmr.tiled import composite_curvature_integrals
from JAX_BSSN.parallel import (
    TileLayout, compute_tiled_bssn_rhs, compute_tiled_bssn_rhs_with_matter,
    initialize_tiled_bssn, make_field_mesh, tiled_rk4_step,
)
from JAX_BSSN.parallel.evolution import tiled_mean_curvature
from tests.test_parallel import gather_small_field

jax.config.update("jax_enable_x64", True)


def state_from_curvature(K, W):
    one = jnp.ones_like(K)
    metric = jnp.eye(3)[:, :, None, None, None] * one
    vector = jnp.zeros((3,) + K.shape)
    return BSSNVariables(metric, W, 0 * metric, K, vector, one, vector)


def test_proper_volume_and_gauge_dispatch():
    x = jnp.arange(16)[:, None, None]
    K = jnp.where(x < 8, -3.0, -1.0)
    W = jnp.where(x < 8, 1.0, 0.5)
    state = state_from_curvature(K, W)
    params = BSSNParameters(gauge=2, nu=0.0)
    assert jnp.allclose(evolve_lapse(state, params), -2 * (K + 11/9), rtol=0, atol=1e-13)
    uniform = state._replace(trace_K=jnp.full_like(K, -3.0))
    assert jnp.allclose(evolve_lapse(uniform, params), 0, rtol=0, atol=1e-13)

    # Unprojected RHS inputs still carry the actual conformal determinant.
    metric = state.conformal_metric.at[0, 0].set(jnp.where(x < 8, 4., 1.))
    alpha = 1.0 + 0.1 * jnp.cos(2 * jnp.pi * x / 16)
    shift = state.shift.at[0].set(0.2)
    state = state._replace(conformal_metric=metric, lapse=alpha, shift=shift)
    params = params._replace(nu=0.1)
    transport = compute_shift_advection(alpha, shift, params) + ko_dissipation(alpha, params)
    expected = -2 * alpha * (K + 1.4) + transport
    assert jnp.allclose(evolve_lapse(state, params), expected, rtol=0, atol=1e-13)
    assert jnp.allclose(evolve_lapse(state, params._replace(gauge=3)),
                        -2 * alpha * K + transport, rtol=0, atol=1e-13)


@pytest.mark.skipif(jax.device_count() < 2, reason="requires two CPU tiles")
def test_only_cosmological_gauge_reduces_across_tiles():
    layout = TileLayout(make_field_mesh((2, 1, 1)), (8, 1, 1))
    tiled = initialize_tiled_bssn(None, BSSNParameters(), layout)
    for gauge in (0, 1, 2):
        params = BSSNParameters(gauge=gauge)
        select = jax.jit(lambda q: tiled_mean_curvature(q, params, layout))
        hlo = select.lower(tiled).compile().as_text().lower().replace("_", "-")
        assert ("all-reduce(" in hlo) == (gauge == 2)


@pytest.mark.skipif(jax.device_count() < 2, reason="requires two CPU tiles")
@pytest.mark.parametrize("endpoint", [False, True])
def test_two_tile_vacuum_and_matter_lapse(endpoint):
    width = 16
    x = jnp.arange(2 * width + int(endpoint))[:, None, None]
    K = jnp.where(x < width, -3.0, -1.0)
    W = jnp.where(x == 2 * width, 0.5, 1.0)
    state = state_from_curvature(K, W)
    params = BSSNParameters(gauge=2, nu=0.0, xl_bc=int(endpoint), xr_bc=int(endpoint))
    layout = TileLayout(make_field_mesh((2, 1, 1)), (width, 1, 1),
                        upper_endpoints=(endpoint, False, False))
    tiled = initialize_tiled_bssn(state, params, layout)
    # In the closed box the first and last nodes own half a cell each.
    weight = jnp.where(endpoint & ((x == 0) | (x == 2 * width)), 0.5, 1.0) / W**3
    mean = jnp.sum(weight * K) / jnp.sum(weight)
    def matter_lapse(q):
        return compute_bssn_rhs_with_matter(q, params, q.conformal_factor, q.shift, q.traceless_K).lapse

    def tiled_matter_lapse(q):
        return compute_tiled_bssn_rhs_with_matter(
            q, params, layout, q.conformal_factor, q.shift, q.traceless_K).lapse

    serial = jax.jit(matter_lapse)(state)
    interior = slice(1, -1) if endpoint else slice(None)
    assert jnp.allclose(serial[interior], (-2 * (K - mean))[interior], rtol=0, atol=1e-12)
    vacuum = jax.jit(lambda q: compute_tiled_bssn_rhs(q, params, layout).lapse)(tiled)
    for lapse in (vacuum, jax.jit(tiled_matter_lapse)(tiled)):
        actual = gather_small_field(lapse, layout.tile_shape, endpoints=layout.upper_endpoints)
        assert jnp.allclose(actual, serial, rtol=0, atol=1e-12)


@pytest.mark.skipif(jax.device_count() < 2, reason="requires two CPU tiles")
def test_two_tile_rk4_recomputes_stage_mean():
    x = 2 * jnp.pi * jnp.arange(16)[:, None, None] / 16
    state = state_from_curvature(-0.4 + 0.1*jnp.sin(x), 1.0 + 0.05*jnp.sin(x))
    params = BSSNParameters(gauge=2, dx=0.25, dt=0.02, nu=0.0)
    layout = TileLayout(make_field_mesh((2, 1, 1)), (8, 1, 1))
    tiled = initialize_tiled_bssn(state, params, layout)
    actual = jax.jit(lambda q: tiled_rk4_step(q, params, layout))(tiled)
    expected = rk4_step(state, params)
    for field, reference in zip(actual, expected):
        assert jnp.allclose(gather_small_field(field, layout.tile_shape), reference,
                            rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("spherical", [True, False])
def test_cartoon_mean_uses_compact_physical_grid(spherical):
    nr, nz = 12, 1 if spherical else 9
    i = jnp.arange(-4, nr)[:, None, None]
    z = jnp.arange(nz)[None, None, :]
    K = -0.5 + 0.02 * i + 0.001 * z**2
    W = 1.0 + 0.01 * (i + z)
    state = state_from_curvature(K, W)
    params = BSSNParameters(gauge=2, nu=0.0, dx=1.0, x_min=-3.5, y_min=-4.0,
                            z_min=-4.0, xr_bc=1, zl_bc=int(not spherical), zr_bc=int(not spherical))
    if spherical:
        # Reconstruction discards zz and uses yy for both tangential directions.
        metric = state.conformal_metric.at[2, 2].set(2.0 + 0.01*i)
        state = state._replace(conformal_metric=metric)
    # Independent shell/annulus volumes with half-z cells on physical faces.
    r = jnp.arange(nr)[:, None, None] + 0.5
    weights = 3*r**2 + 0.25 if spherical else 2*r*jnp.where((z == 0) | (z == nz-1), 0.5, 1.0)
    weights = weights / W[4:]**3
    mean = jnp.sum(weights * K[4:]) / jnp.sum(weights)
    rhs = compute_cartoon_rhs if spherical else compute_axisymmetric_rhs
    lapse = jax.jit(lambda q: rhs(q, params).lapse)(state)
    interior = (slice(4, -1), 0, slice(None) if spherical else slice(1, -1))
    assert jnp.allclose(lapse[interior], -2 * (K[interior] - mean), rtol=0, atol=2e-12)


def test_composite_integrals_and_shared_fmr_stage_mean():
    hierarchy = FMRHierarchySpec((FMRPatchSpec((3,)*3, (8,)*3),
                                  FMRPatchSpec((2,)*3, (4,)*3)))
    params = BSSNParameters(gauge=2, dx=0.2, nu=0.0)
    def initial(xyz, p):
        x, y, z = xyz
        K = -2 + x + 0.2*y*z + p.dx
        W = 1 + 0.2*(x + y + z)
        return state_from_curvature(K, W)

    states, parameters, layouts = initialize_tiled_fmr(initial, params, (12,)*3, hierarchy)
    expected = jnp.zeros(2)
    for level, (p, layout) in enumerate(zip(parameters, layouts)):
        shape = layout.active_shape
        xyz = jnp.meshgrid(*(origin + jnp.arange(n)*p.dx for origin, n in
                             zip((p.x_min, p.y_min, p.z_min), shape)), indexing="ij")
        state = initial(xyz, p)
        density = 1 / state.conformal_factor**3
        values = jnp.stack((state.trace_K * density, density))
        # Integrate the eight corners of each cell; only root cells wrap.
        cells = sum(jnp.roll(values, corner, axis=(1, 2, 3))
                    for corner in itertools.product((0, -1), repeat=3)) / 8
        if level:
            cells = cells[:, :-1, :-1, :-1]
        if level < len(hierarchy.patches):
            child = hierarchy.patches[level]
            covered = tuple(slice(lo, hi) for lo, hi in zip(child.coarse_lo, child.coarse_hi))
            cells = cells.at[(slice(None), *covered)].set(0.0)
        expected += p.dx**3 * cells.sum(axis=(1, 2, 3))

    actual = composite_curvature_integrals(states, parameters, hierarchy, layouts)
    assert jnp.allclose(actual, expected, rtol=1e-12, atol=1e-12)
    mean = expected[0] / expected[1]
    def stage_lapse(q):
        _, rhs = fmr_stage(q, parameters, hierarchy, layouts=layouts)
        return tuple(rate.lapse for rate in rhs)
    for lapse, state, layout in zip(jax.jit(stage_lapse)(states), states, layouts):
        owned = (0, 0, 0) + tuple(slice(layout.guard_cells, layout.guard_cells+n) for n in layout.active_shape)
        assert jnp.allclose(lapse[owned], -2*(state.trace_K[owned] - mean), rtol=1e-12, atol=1e-12)


def test_zero_thickness_child_owns_no_volume():
    hierarchy = FMRHierarchySpec((FMRPatchSpec((4, 3, 3), (4, 6, 6)),))
    params = BSSNParameters(gauge=2, dx=0.25)
    states, parameters, layouts = initialize_tiled_fmr(None, params, (10,)*3, hierarchy)
    root, child = states
    root = root._replace(trace_K=jnp.full_like(root.trace_K, -2.0))
    child = child._replace(trace_K=jnp.full_like(child.trace_K, -9.0))
    totals = composite_curvature_integrals((root, child), parameters, hierarchy, layouts)
    expected = (10 * params.dx)**3 * jnp.array([-2.0, 1.0])
    assert jnp.allclose(totals, expected, rtol=0, atol=1e-12)
