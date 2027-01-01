"""Lapse and shift evolution equations."""

import jax
import jax.numpy as jnp

from JAX_BSSN.bssn.geometry import W_FLOOR_VALUE
from JAX_BSSN.bssn.tensor_algebra import determinant_3x3_metric
from JAX_BSSN.evolution.coordinates import cartesian_volume_weights
from JAX_BSSN.evolution.spatial_derivatives import (
    diff1_physical, diff1_upwind_physical, ko_dissipation,
)
from jax import jit

from JAX_BSSN.bssn.variables import BSSNParameters, BSSNVariables, periodic_axes


@jit
def compute_shift_derivatives(
    shift: jnp.ndarray, params: BSSNParameters
) -> jnp.ndarray:
    """
    Compute spatial derivatives of the shift vector.

    The returned tensor is indexed as d_beta[i, j] = partial_j beta^i.
    Keeping the component and derivative axes separate is important for the
    weighted Lie derivative terms in the nonzero-shift BSSN equations.
    """

    d_beta = jnp.stack(
        [
            jnp.stack(
                [
                    diff1_physical(shift[i, ...], j, params)
                    for j in range(3)
                ],
                axis=0,
            )
            for i in range(3)
        ],
        axis=0,
    )

    return d_beta


@jit
def compute_shift_advection(
    field: jnp.ndarray, shift: jnp.ndarray, params: BSSNParameters
) -> jnp.ndarray:
    """Return the upwinded shift-advection term ``beta^i partial_i field``.

    ``diff1_upwind_field`` interprets its coefficient with the sign it has on
    the right-hand side. Passing ``shift[i]`` therefore selects the stable
    lop-sided stencil for the BSSN convention
    ``partial_t field = ... + beta^i partial_i field``. Only transport terms
    use this helper; derivatives of the shift in Lie and geometric terms must
    continue to use :func:`compute_shift_derivatives`.
    """

    spatial_start = field.ndim - 3
    directional_terms = [
        shift[direction]
        * diff1_upwind_physical(field, shift[direction], spatial_start + direction, params)
        for direction in range(3)
    ]
    return sum(directional_terms)


def curvature_volume_integrals(K, W, metric, coordinate_volume):
    """Return the integrals of K and unity over proper spatial volume."""
    W_floor = jnp.maximum(W, W_FLOOR_VALUE)
    density = jnp.sqrt(determinant_3x3_metric(metric)) / W_floor**3
    # Excluded guards and covered vertices can hold invalid geometry.
    coordinate_volume = jnp.asarray(coordinate_volume, dtype=K.dtype)
    included = coordinate_volume > 0
    volume = jnp.where(included, coordinate_volume * density, 0.0)
    return jnp.stack((jnp.sum(jnp.where(included, K * volume, 0.0)), jnp.sum(volume)))


def cartesian_mean_curvature(vars, params):
    """Proper-volume mean for a complete Cartesian domain on one array."""
    shape = vars.trace_K.shape
    owned = shape if params.owned_shape is None else params.owned_shape
    indices = tuple(jnp.arange(n) - params.guard_cells for n in shape)
    reduced = tuple(n == 1 for n in owned) if params.reduced_axes is None else params.reduced_axes
    weights = cartesian_volume_weights(indices, (0, 0, 0), tuple(n - 1 for n in owned),
                                       params.dx, periodic_axes(params), reduced)
    integral_K, volume = curvature_volume_integrals(
        vars.trace_K, vars.conformal_factor, vars.conformal_metric, weights)
    return integral_K / volume


@jit
def evolve_lapse(vars: BSSNVariables, params: BSSNParameters, *, mean_K=None) -> jnp.ndarray:
    """
    Evolve lapse function.

    Args:
        vars: Current BSSN variables
        params: Evolution parameters
        mean_K: Optional domain-wide proper-volume mean for the current stage.

    Returns:
        Time derivative of lapse
    """
    def harmonic_slicing(_):
        return -jnp.power(vars.lapse, 2) * vars.trace_K

    def one_plus_log_slicing(_):
        return -2.0 * vars.lapse * vars.trace_K

    def cosmological_slicing(_):
        reference_K = (cartesian_mean_curvature(vars, params) if mean_K is None
                       else jnp.asarray(mean_K, dtype=vars.trace_K.dtype))
        return -2.0 * vars.lapse * (vars.trace_K - reference_K)

    slicing_term = jax.lax.cond(
        params.gauge == 0,
        harmonic_slicing,
        lambda _: jax.lax.cond(
            params.gauge == 2,
            cosmological_slicing,
            one_plus_log_slicing,
            operand=None,
        ),
        operand=None,
    )
    # choose the lapse source term without leaving JIT-compatible control flow

    advection_term = compute_shift_advection(vars.lapse, vars.shift, params)
    # advect the lapse with the shift using the production upwind operator

    dissipation_term = ko_dissipation(vars.lapse, params)
    # compute dissipation term

    return slicing_term + advection_term + dissipation_term


@jit
def evolve_shift(vars: BSSNVariables, params: BSSNParameters) -> jnp.ndarray:
    """
    Evolve shift vector β^i using Gamma driver.


    Args:
        vars: Current BSSN variables
        params: Evolution parameters

    Returns:
        Time derivative of shift
    """
    shift = vars.shift
    # unpack the shift vector

    advection_term = compute_shift_advection(shift, shift, params)
    # beta^j partial_j beta^i, with only this transport derivative upwinded

    gamma_driver_term = params.g * vars.conformal_connection
    # single-variable Gamma-driver source for beta^i

    damping_term = -params.eta * shift
    # linear damping of the shift

    dt_beta = gamma_driver_term + advection_term + damping_term

    # beta is shape (3, ni, nj, nk)

    dissipation_term = ko_dissipation(shift, params)
    # compute dissipation term

    return dt_beta + dissipation_term
