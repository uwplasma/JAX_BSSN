"""Uniform physical Cartesian coordinates, including staggered Yee sites."""

import jax.numpy as jnp


def axis_coordinates(size, direction, params, dtype, site="C"):
    """Return centers or their upper vertices, including parity ghosts.

    A ``V`` site is the upper half-cell neighbour of the ``C`` site sharing its
    index, ``V = C + dx/2``.  This is PyPIC3D's convention: a C-to-V transfer in
    ``PyPIC3D.relativity.field_interpolation.location_interpolate`` averages with
    the upper neighbour, so ``V[i] = (C[i] + C[i+1])/2``.
    """
    minimum = (params.x_min, params.y_min, params.z_min)[direction]
    offset = 0.5 if site == "V" else 0.0
    return jnp.asarray(minimum, dtype=dtype) + jnp.asarray(params.dx, dtype=dtype) * (
        jnp.arange(size, dtype=dtype) + offset
    )


def grid_coordinates(shape, params, dtype, location=("C", "C", "C")):
    """Broadcast physical sample coordinates over three spatial dimensions."""
    return tuple(
        axis_coordinates(size, d, params, dtype, site).reshape(
            (1,) * d + (size,) + (1,) * (2 - d)
        )
        for d, (size, site) in enumerate(zip(shape, location))
    )


def cylindrical_volume_weights(shape, params, dtype, location=("C", "C", "C")):
    """Cylindrical coordinate-volume weights; common cell factors cancel in norms."""
    rho = axis_coordinates(shape[0], 0, params, dtype, location[0])
    return jnp.broadcast_to(jnp.abs(rho)[:, None], (shape[0], shape[-1]))


def cartesian_volume_weights(indices, lo, hi, dx, periodic, reduced):
    """Coordinate volume assigned to vertices of an inclusive Cartesian box.

    Closed intervals share each cell equally between its endpoints. A periodic
    interval includes the wraparound cell. Reduced directions have unit extent.
    """
    volume = 1.0
    for d, nodes in enumerate(indices):
        inside = (lo[d] <= nodes) & (nodes <= hi[d])
        ends = (nodes == lo[d]).astype(int) + (nodes == hi[d]).astype(int)
        length = dx * jnp.where(periodic[d], 1.0, 1.0 - 0.5 * ends)
        weights = jnp.where(inside, jnp.where(reduced[d], 1.0, length), 0.0)
        dims = [1, 1, 1]
        dims[d] = nodes.size
        volume = volume * weights.reshape(dims)
    return volume
