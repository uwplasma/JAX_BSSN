"""Stage-wise z-axis axisymmetric Cartoon evolution."""

import jax
import jax.numpy as jnp
from jax import jit

from JAX_BSSN.bssn.shift_and_lapse import curvature_volume_integrals
from JAX_BSSN.bssn.variables import BSSNParameters, BSSNVariables
from JAX_BSSN.cartoon.axisymmetry.reconstruction import (
    AXISYMMETRIC_GHOST_CELLS,
    fill_axisymmetric_ghosts,
    project_axisymmetric_rhs,
    reconstruct_axisymmetric_support,
)
from JAX_BSSN.evolution.time_evolve import (
    compute_bssn_rhs,
    enforce_algebraic_constraints,
)


@jit
def compute_axisymmetric_rhs(
    vars: BSSNVariables, params: BSSNParameters
) -> BSSNVariables:
    """Evaluate the unchanged Cartesian BSSN RHS on reconstructed support."""

    def mean(_):
        K = vars.trace_K[AXISYMMETRIC_GHOST_CELLS:]
        W = vars.conformal_factor[AXISYMMETRIC_GHOST_CELLS:]
        metric = vars.conformal_metric[:, :, AXISYMMETRIC_GHOST_CELLS:]
        # Annular areas times the length represented by each z sample.
        edge = jnp.arange(K.shape[0] + 1, dtype=K.dtype) * params.dx
        nz = K.shape[-1]
        z = jnp.arange(nz)
        closed = (params.zl_bc != 0) | (params.zr_bc != 0)
        dz = params.dx * jnp.where(closed & ((z == 0) | (z == nz - 1)), 0.5, 1.0)
        weights = jnp.diff(edge**2)[:, None, None] * dz
        integral_K, volume = curvature_volume_integrals(K, W, metric, weights)
        return integral_K / volume

    mean_K = jax.lax.cond(params.gauge == 2, mean, lambda _: jnp.zeros((), vars.trace_K.dtype), None)
    support_vars = reconstruct_axisymmetric_support(vars, params)
    support_rhs = compute_bssn_rhs(support_vars, params, mean_K=mean_K)
    return project_axisymmetric_rhs(support_rhs)


def _add_scaled(vars, rhs, scale):
    return BSSNVariables(
        *(field + scale * derivative for field, derivative in zip(vars, rhs))
    )


def _prepare_stage(vars):
    vars = enforce_algebraic_constraints(vars)
    return fill_axisymmetric_ghosts(vars)


@jit
def axisymmetric_rk4_step(
    vars: BSSNVariables, params: BSSNParameters
) -> BSSNVariables:
    """Advance one compact axisymmetric Cartoon step with classical RK4."""

    dt = params.dt
    vars = _prepare_stage(vars)
    k1 = compute_axisymmetric_rhs(vars, params)

    midpoint = _prepare_stage(_add_scaled(vars, k1, 0.5 * dt))
    k2 = compute_axisymmetric_rhs(midpoint, params)

    midpoint = _prepare_stage(_add_scaled(vars, k2, 0.5 * dt))
    k3 = compute_axisymmetric_rhs(midpoint, params)

    endpoint = _prepare_stage(_add_scaled(vars, k3, dt))
    k4 = compute_axisymmetric_rhs(endpoint, params)

    new_vars = BSSNVariables(
        *(
            field + (dt / 6.0) * (d1 + 2.0 * d2 + 2.0 * d3 + d4)
            for field, d1, d2, d3, d4 in zip(vars, k1, k2, k3, k4)
        )
    )
    return _prepare_stage(new_vars)


__all__ = ["axisymmetric_rk4_step", "compute_axisymmetric_rhs"]
