"""Pointwise coordinate transformations for stationary physical ADM data."""

import jax.numpy as jnp
from jax import jit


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

    # The notebook labels the contravariant shift β^i by component.
    beta_r, beta_theta, beta_phi = beta
    gamma_rr, gamma_r_theta, gamma_r_phi = gamma[0]
    gamma_theta_theta = gamma[1, 1]
    gamma_theta_phi = gamma[1, 2]
    gamma_phi_phi = gamma[2, 2]

    # T = t + h(r, θ),  R = r + p(r, θ),  Φ = φ + f(r, θ).
    # The time-azimuth block is unchanged by these coordinate shifts.
    g_tt = (
        -alpha**2 + beta_r**2 * gamma_rr
        + 2 * beta_r * (beta_theta * gamma_r_theta + beta_phi * gamma_r_phi)
        + beta_theta**2 * gamma_theta_theta
        + 2 * beta_theta * beta_phi * gamma_theta_phi
        + beta_phi**2 * gamma_phi_phi
    )
    g_t_phi = beta_r * gamma_r_phi + beta_theta * gamma_theta_phi + beta_phi * gamma_phi_phi
    g_phi_phi = gamma_phi_phi

    # The repeated five-term polynomial in gBLExplicit is -det(γ).
    minus_det_gamma = (
        gamma_r_phi**2 * gamma_theta_theta
        - 2 * gamma_r_theta * gamma_r_phi * gamma_theta_phi
        + gamma_rr * gamma_theta_phi**2
        + gamma_r_theta**2 * gamma_phi_phi
        - gamma_rr * gamma_theta_theta * gamma_phi_phi
    )
    theta_denominator = (
        alpha**2 * (gamma_r_phi**2 - gamma_rr * gamma_phi_phi)
        - beta_theta**2 * minus_det_gamma
    )
    g_theta_theta = alpha**2 * minus_det_gamma / theta_denominator

    # Match g_θθ = R² + a² cos²θ on the positive radius branch.
    R = jnp.sqrt(g_theta_theta - a**2 * jnp.cos(theta)**2)

    if dR_dr is None:
        # Kerr-Newman matching (gBL).
        g_RR = g_theta_theta / (R**2 - 2 * M * R + a**2 + Q**2)
    else:
        # Before matching (gFinal), dR/dr = 1 + ∂_r p at fixed θ.
        radial_denominator = (
            alpha**2 * gamma_phi_phi
            + beta_r**2 * (gamma_r_phi**2 - gamma_rr * gamma_phi_phi)
            + 2 * beta_r * beta_theta * (gamma_r_phi * gamma_theta_phi - gamma_r_theta * gamma_phi_phi)
            + beta_theta**2 * (gamma_theta_phi**2 - gamma_theta_theta * gamma_phi_phi)
        )
        g_RR = -theta_denominator / (radial_denominator * dR_dr**2)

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
