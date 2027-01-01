import jax
import jax.numpy as jnp
import pytest

from JAX_BSSN.utilities import diagonalize

jax.config.update("jax_enable_x64", True)


@pytest.mark.parametrize("Q", [0.0, 0.6])
def test_spherical_from_ingoing_kerr_schild(Q):
    r = jnp.array([2.5, 4.0, 10.0])
    theta = jnp.array([0.4, 1.2])[:, None]
    H = 2 / r - Q**2 / r**2
    alpha = 1 / jnp.sqrt(1 + H)
    beta = jnp.zeros((3, 2, 3)).at[0].set(H / (1 + H))
    gamma = jnp.zeros((3, 3, 2, 3))
    gamma = gamma.at[0, 0].set(1 + H)
    gamma = gamma.at[1, 1].set(r**2)
    gamma = gamma.at[2, 2].set(r**2 * jnp.sin(theta)**2)

    f = 1 - H
    expected = jnp.zeros((4, 4, 2, 3))
    expected = expected.at[0, 0].set(-f)
    expected = expected.at[1, 1].set(1 / f)
    expected = expected.at[2, 2].set(r**2)
    expected = expected.at[3, 3].set(r**2 * jnp.sin(theta)**2)
    for dR_dr in (None, 1.0):
        R, metric = diagonalize(alpha, beta, gamma, theta, M=1.0, a=0.0, Q=Q, dR_dr=dR_dr)
        assert jnp.allclose(R, r, rtol=1e-12, atol=1e-12)
        assert jnp.allclose(metric, expected, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("Q", [0.0, 0.4])
def test_recovers_kerr_newman_from_mixed_coordinates(Q):
    M, a = 1.0, 0.7
    R = jnp.array([3.0, 5.0, 8.0])
    theta = jnp.array([0.5, 1.2, 1.8])
    sigma = R**2 + a**2 * jnp.cos(theta)**2
    delta = R**2 - 2 * M * R + a**2 + Q**2
    sin2 = jnp.sin(theta)**2
    H = (2 * M * R - Q**2) / sigma

    kerr = jnp.zeros((4, 4, 3))
    kerr = kerr.at[0, 0].set(H - 1)
    kerr = kerr.at[0, 3].set(-a * H * sin2)
    kerr = kerr.at[3, 0].set(kerr[0, 3])
    kerr = kerr.at[1, 1].set(sigma / delta)
    kerr = kerr.at[2, 2].set(sigma)
    kerr = kerr.at[3, 3].set((R**2 + a**2 + H * a**2 * sin2) * sin2)

    # Pull back the analytical metric with nonzero h, p and f gradients.
    J = jnp.array([[1., 0.2, -0.3, 0.],
                   [0., 1.4,  0.5, 0.],
                   [0., 0.0,  1.0, 0.],
                   [0., 0.1,  0.2, 1.]])
    adm = jnp.einsum('ia,ijn,jb->nab', J, kerr, J)
    gamma = adm[:, 1:, 1:]
    beta = jnp.linalg.solve(gamma, adm[:, 1:, :1])[:, :, 0]
    alpha = jnp.sqrt(jnp.sum(beta * adm[:, 0, 1:], axis=1) - adm[:, 0, 0])
    gamma = jnp.moveaxis(gamma, 0, -1)

    for dR_dr in (None, J[1, 1]):
        radius, metric = diagonalize(alpha, beta.T, gamma, theta, M, a, Q, dR_dr)
        assert jnp.allclose(radius, R, rtol=1e-12, atol=1e-12)
        assert jnp.allclose(metric, kerr, rtol=1e-12, atol=1e-12)
