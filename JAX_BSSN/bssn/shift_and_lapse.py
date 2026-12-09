"""Lapse and shift evolution equations."""

import jax
import jax.numpy as jnp

from JAX_BSSN.evolution.spatial_derivatives import (
    diff1_physical, diff1_upwind_physical, ko_dissipation,
)
from jax import jit

from JAX_BSSN.bssn.variables import BSSNParameters, BSSNVariables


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

@jit
def evolve_lapse(vars: BSSNVariables, params: BSSNParameters) -> jnp.ndarray:
    """
    Evolve lapse function.

    Args:
        vars: Current BSSN variables
        params: Evolution parameters

    Returns:
        Time derivative of lapse
    """
    def harmonic_slicing(_):
        return -jnp.power(vars.lapse, 2) * vars.trace_K

    def one_plus_log_slicing(_):
        return -2.0 * vars.lapse * vars.trace_K

    def cosmological_slicing(_):
        mean_K = jnp.mean(vars.trace_K)
        return -2.0 * vars.lapse * (vars.trace_K - mean_K)
        # subtract the mean of K to prevent runaway growth of the lapse in
        # simulations with global expansion

    slicing_term = jax.lax.cond(
        params.gauge == 0,
        harmonic_slicing,
        lambda _: jax.lax.cond(
            params.gauge == 1,
            one_plus_log_slicing,
            cosmological_slicing,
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
