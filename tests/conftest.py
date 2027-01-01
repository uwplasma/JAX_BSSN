"""Release compiled JAX/XLA caches between test modules to bound CI memory."""

import gc

import jax
import pytest


@pytest.fixture(autouse=True, scope="module")
def _clear_jax_caches_after_module():
    yield
    jax.clear_caches()
    gc.collect()
