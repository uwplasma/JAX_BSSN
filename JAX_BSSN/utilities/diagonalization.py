"""Pointwise coordinate transformations for stationary physical ADM data."""

import jax.numpy as jnp
from jax import jit

from JAX_BSSN.bssn.tensor_algebra import invert_3x3_metric


@jit
def diagonalize(alpha, beta, gamma, theta, M, a=0.0, Q=0.0, dR_dr=None):
    """Return (R, g_ab) in Boyer-Lindquist-like (T, R, theta, Phi) coordinates.

    Use physical spherical-coordinate components (r, theta, phi), not
    Cartesian Cartoon components. beta^i and gamma_ij have shapes (3, *grid)
    and (3, 3, *grid). The result has shape (4, 4, *grid) on the input samples.

    Match g_theta_theta to Kerr-Newman with spin length a = J/M to infer
    positive R. For spherical data set a = 0; R is then the areal radius.
    The time-azimuth component is retained from the ADM data.

    By default g_RR is matched to Kerr-Newman with mass M and geometrized
    charge Q. Supply dR_dr at fixed theta to measure g_RR independently
    of M and Q (use 1 for an areal radial grid in spherical symmetry).
    The transformation assumes integrable shifts and a nonsingular chart
    away from the axis.
    """
    beta_lower = jnp.einsum('ij...,j...->i...', gamma, beta)
    g_tt = -alpha**2 + jnp.einsum('i...,i...->...', beta, beta_lower)
    g_t_phi = beta_lower[2]
    g_phi_phi = gamma[2, 2]

    # theta is unchanged, so g^theta theta is invariant. Once the mixed
    # theta terms vanish its reciprocal is the new covariant component.
    gamma_inv = invert_3x3_metric(gamma)
    inv_theta_theta = gamma_inv[1, 1] - (beta[1] / alpha)**2
    g_theta_theta = 1.0 / inv_theta_theta
    R = jnp.sqrt(g_theta_theta - a**2 * jnp.cos(theta)**2)

    if dR_dr is None:
        delta = R**2 - 2 * M * R + a**2 + Q**2
        g_RR = g_theta_theta / delta
    else:
        # g^R theta = 0 fixes R_theta = -R_r g^r theta / g^theta theta.
        inv_rr = gamma_inv[0, 0] - (beta[0] / alpha)**2
        inv_r_theta = gamma_inv[0, 1] - beta[0] * beta[1] / alpha**2
        g_RR = 1.0 / (dR_dr**2 * (inv_rr - inv_r_theta**2 / inv_theta_theta))

    R, g_tt, g_RR, g_theta_theta, g_t_phi, g_phi_phi = jnp.broadcast_arrays(
        R, g_tt, g_RR, g_theta_theta, g_t_phi, g_phi_phi
    )
    zero = jnp.zeros_like(R)
    metric = jnp.array([
        [g_tt, zero, zero, g_t_phi],
        [zero, g_RR, zero, zero],
        [zero, zero, g_theta_theta, zero],
        [g_t_phi, zero, zero, g_phi_phi],
    ])
    return R, metric
