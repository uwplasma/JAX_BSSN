"""Stage-wise spherical Cartoon evolution."""

import jax
import jax.numpy as jnp
from jax import jit

from JAX_BSSN.bssn.shift_and_lapse import curvature_volume_integrals
from JAX_BSSN.bssn.variables import BSSNParameters, BSSNVariables
from JAX_BSSN.cartoon.spherical_symmetry.reconstruction import (
    CARTOON_GHOST_CELLS,
    enforce_spherical_symmetry,
    project_cartoon_rhs,
    reconstruct_cartoon_support,
)
from JAX_BSSN.evolution.time_evolve import (
    compute_bssn_rhs,
    enforce_algebraic_constraints,
)


@jit
def compute_cartoon_rhs(
    vars: BSSNVariables, params: BSSNParameters
) -> BSSNVariables:
    """Evaluate the Cartesian BSSN RHS and project it onto compact storage."""

    def mean(_):
        K = vars.trace_K[CARTOON_GHOST_CELLS:]
        W = vars.conformal_factor[CARTOON_GHOST_CELLS:]
        # The radial and yy tangential profiles define the metric used by reconstruction.
        metric = enforce_spherical_symmetry(vars).conformal_metric[:, :, CARTOON_GHOST_CELLS:]
        # Positive-radius samples are shell centres. The common 4 pi / 3 cancels.
        edge = jnp.arange(K.shape[0] + 1, dtype=K.dtype) * params.dx
        weights = jnp.diff(edge**3)[:, None, None]
        integral_K, volume = curvature_volume_integrals(K, W, metric, weights)
        return integral_K / volume

    mean_K = jax.lax.cond(params.gauge == 2, mean, lambda _: jnp.zeros((), vars.trace_K.dtype), None)
    support_vars = reconstruct_cartoon_support(vars, params)
    support_rhs = compute_bssn_rhs(support_vars, params, mean_K=mean_K)
    return project_cartoon_rhs(support_rhs)


def _add_scaled(vars, rhs, scale):
    return BSSNVariables(
        *(field + scale * derivative for field, derivative in zip(vars, rhs))
    )


def _prepare_stage(vars):
    # Symmetry first: discarding the forbidden components changes det(gamma)
    # and the trace of A, so running it second would undo the algebraic
    # projection. The algebraic projection, in turn, maps diag(r, t, t) to
    # diag(r, t', t') and scales by parity-even factors, so it preserves both
    # the symmetric subspace and the ghost parity that symmetry just built.
    vars = enforce_spherical_symmetry(vars)
    return enforce_algebraic_constraints(vars)


@jit
def cartoon_rk4_step(
    vars: BSSNVariables, params: BSSNParameters
) -> BSSNVariables:
    """Advance one compact spherical Cartoon step with classical RK4."""

    dt = params.dt
    vars = _prepare_stage(vars)

    k1 = compute_cartoon_rhs(vars, params)

    midpoint = _prepare_stage(_add_scaled(vars, k1, 0.5 * dt))
    k2 = compute_cartoon_rhs(midpoint, params)

    midpoint = _prepare_stage(_add_scaled(vars, k2, 0.5 * dt))
    k3 = compute_cartoon_rhs(midpoint, params)

    endpoint = _prepare_stage(_add_scaled(vars, k3, dt))
    k4 = compute_cartoon_rhs(endpoint, params)

    new_vars = BSSNVariables(
        *(
            field
            + (dt / 6.0) * (d1 + 2.0 * d2 + 2.0 * d3 + d4)
            for field, d1, d2, d3, d4 in zip(vars, k1, k2, k3, k4)
        )
    )

    return _prepare_stage(new_vars)
